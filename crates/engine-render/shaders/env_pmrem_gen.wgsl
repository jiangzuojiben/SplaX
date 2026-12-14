// P0: GPU Compute Octahedral PMREM Pre-Filter Generator (Equirectangular HDRI -> 6-Mip GGX Octahedral IBL).
// Entry 1 (`cs_equirect_to_oct`): projects equirectangular environment texture into Mip 0 (256x256 octahedral).
// Entry 2 (`cs_pmrem_convolve`): GGX importance-sampled specular pre-filtering for Mips 1..5 (roughness = mip / 5.0).
// Strictly 0 Storage Buffers, 1 Sampled Texture, 1 Sampler, 1 Storage Texture (100% WebGPU Core compliant).

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

struct PmremUniform {
    dims_mip: vec4<u32>, // x = dst_dim, y = mip_level, z = sample_count, w = 0
    params: vec4<f32>,   // x = roughness, y = max_radiance_clamp, z = 0, w = 0
};

@group(0) @binding(0) var<uniform> pmrem_u: PmremUniform;
@group(0) @binding(1) var src_env: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var dst_mip: texture_storage_2d<rgba16float, write>;

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

fn decode_oct_uv(uv: vec2<f32>) -> vec3<f32> {
    let e = uv * 2.0 - vec2<f32>(1.0);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    return normalize(v);
}

fn encode_oct_uv(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z <= 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn dir_to_equirect_uv(d: vec3<f32>) -> vec2<f32> {
    let phi = atan2(d.z, d.x); // [-PI, PI]
    let theta = acos(clamp(d.y, -1.0, 1.0)); // [0, PI]
    return vec2<f32>(fract(phi / TWO_PI + 0.5), clamp(theta / PI, 0.001, 0.999));
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / max(f32(n), 1.0), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = max(roughness * roughness, 0.002);
    let phi = TWO_PI * xi.x;
    let cos_theta = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0, 1.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

@compute @workgroup_size(8, 8, 1)
fn cs_equirect_to_oct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = pmrem_u.dims_mip.x;
    if (gid.x >= dim || gid.y >= dim) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(dim);
    let dir = decode_oct_uv(uv);
    let eq_uv = dir_to_equirect_uv(dir);
    let rad = min(max(textureSampleLevel(src_env, linear_sampler, eq_uv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(pmrem_u.params.y));
    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(rad, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_pmrem_convolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = pmrem_u.dims_mip.x;
    if (gid.x >= dim || gid.y >= dim) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(dim);
    let n = decode_oct_uv(uv);
    let v = n;
    let roughness = clamp(pmrem_u.params.x, 0.04, 1.0);
    let sample_count = max(pmrem_u.dims_mip.z, 16u);
    let max_rad = pmrem_u.params.y;

    var acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var i = 0u; i < sample_count; i = i + 1u) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let nol = max(dot(n, l), 0.0);
        if (nol > 0.0) {
            let oct_uv = encode_oct_uv(l);
            let col = min(max(textureSampleLevel(src_env, linear_sampler, oct_uv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(max_rad));
            acc = acc + col * nol;
            w_sum = w_sum + nol;
        }
    }
    let out_col = acc / max(w_sum, 1e-4);
    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(out_col, 1.0));
}
