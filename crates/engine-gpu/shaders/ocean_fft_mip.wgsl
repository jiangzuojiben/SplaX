// Compute Mipmap Downsampler for `GpuOceanFft` 2D Array Textures (`Rgba16Float`).
// Preserves anti-aliased displacement & boosts Toksvig variance into `.w` roughness channel.

struct FftMipUniform {
    src_dims: vec2<u32>,
    dst_dims: vec2<u32>,
    cascades: u32,
    is_normal: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: FftMipUniform;
@group(0) @binding(1) var src_arr: texture_2d_array<f32>;
@group(0) @binding(2) var dst_arr: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_fft_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.z;
    if (gid.x >= u.dst_dims.x || gid.y >= u.dst_dims.y || c >= u.cascades) {
        return;
    }
    let x0 = min(gid.x * 2u, u.src_dims.x - 1u);
    let y0 = min(gid.y * 2u, u.src_dims.y - 1u);
    let x1 = min(x0 + 1u, u.src_dims.x - 1u);
    let y1 = min(y0 + 1u, u.src_dims.y - 1u);

    let a = textureLoad(src_arr, vec2<i32>(i32(x0), i32(y0)), i32(c), 0);
    let b = textureLoad(src_arr, vec2<i32>(i32(x1), i32(y0)), i32(c), 0);
    let d = textureLoad(src_arr, vec2<i32>(i32(x0), i32(y1)), i32(c), 0);
    let e = textureLoad(src_arr, vec2<i32>(i32(x1), i32(y1)), i32(c), 0);

    var avg = 0.25 * (a + b + d + e);
    if (u.is_normal != 0u) {
        // Toksvig variance energy: slope variance lost to downsampling becomes GGX roughness boost!
        let mean_xz = avg.xy;
        let var_xz = 0.25 * (
            dot(a.xy - mean_xz, a.xy - mean_xz) +
            dot(b.xy - mean_xz, b.xy - mean_xz) +
            dot(d.xy - mean_xz, d.xy - mean_xz) +
            dot(e.xy - mean_xz, e.xy - mean_xz)
        );
        avg.w = clamp(avg.w + var_xz * 1.5, 0.0, 1.0);
    }
    textureStore(dst_arr, vec2<i32>(gid.xy), i32(c), avg);
}
