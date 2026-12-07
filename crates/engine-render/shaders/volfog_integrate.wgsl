// Phase 4 Global 80x45x64 Froxel Volumetric Fog Front-to-Back Integration Pass (`@workgroup_size(8, 8, 1)`):
// Accumulates Hillaire (2015) analytical scattering & transmittance along all 64 depth slices
// into `out_integrated_3d` (Rgba16Float: .rgb = in-scatter, .a = transmittance).

struct VolFogUniform {
    scatter_density: vec4<f32>,
    height_aniso: vec4<f32>,
    noise_time: vec4<f32>,
    dims_flags: vec4<u32>,
    start_params: vec4<f32>, // x = start_distance, y = start_fade_distance
};

@group(0) @binding(0) var<uniform> fog_u: VolFogUniform;
@group(0) @binding(1) var in_scatter_3d: texture_3d<f32>;
@group(0) @binding(2) var out_integrated_3d: texture_storage_3d<rgba16float, write>;

fn fog_slice_depth(slice_frac: f32, near_p: f32, max_d: f32, is_ortho: bool) -> f32 {
    if (is_ortho) {
        return mix(near_p, max_d, slice_frac);
    }
    return near_p * pow(max(max_d / near_p, 1.01), slice_frac);
}

@compute @workgroup_size(8, 8, 1)
fn cs_volfog_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fdims = fog_u.dims_flags.xyz;
    if (gid.x >= fdims.x || gid.y >= fdims.y) {
        return;
    }

    let near_p = max(fog_u.noise_time.w, 0.05);
    let eff_near = max(near_p, fog_u.start_params.x);
    let max_d = max(fog_u.height_aniso.w, eff_near + 0.5);
    let is_ortho = (fog_u.dims_flags.w & 2u) != 0u;
    let inv_d = 1.0 / f32(fdims.z);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(fdims.xy);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let view_ray_len = select(
        length(vec3<f32>(ndc_x * fog_u.start_params.z, ndc_y * fog_u.start_params.w, -1.0)),
        1.0,
        is_ortho
    );

    var accum_scatter = vec3<f32>(0.0);
    var accum_trans = 1.0;

    for (var z = 0u; z < fdims.z; z = z + 1u) {
        let z0 = fog_slice_depth(f32(z) * inv_d, eff_near, max_d, is_ortho);
        let z1 = fog_slice_depth(f32(z + 1u) * inv_d, eff_near, max_d, is_ortho);
        let dt = max(z1 - z0, 1e-4) * view_ray_len;

        let voxel = textureLoad(in_scatter_3d, vec3<i32>(i32(gid.x), i32(gid.y), i32(z)), 0);
        let scatter = max(voxel.rgb, vec3<f32>(0.0));
        let sigma_t = max(voxel.a, 0.0);

        let step_trans = exp(-sigma_t * dt);
        let integ = select(
            scatter * dt,
            scatter * (1.0 - step_trans) / max(sigma_t, 1e-5),
            sigma_t > 1e-5
        );
        accum_scatter = accum_scatter + accum_trans * integ;
        accum_trans = accum_trans * step_trans;

        textureStore(
            out_integrated_3d,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
            vec4<f32>(accum_scatter, accum_trans)
        );
    }
}
