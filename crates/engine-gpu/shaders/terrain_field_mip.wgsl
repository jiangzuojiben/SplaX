// Compute mipmap downsampler for shared `GpuTerrainField` (`Rgba16Float`).
// Mode 0: height + world normal (averages height, averages & renormalizes normal).
// Mode 1: biome/moisture/flow (box-averages moisture & flow, preserves nearest biome id).

struct MipUniform {
    src_dims: vec2<u32>,
    dst_dims: vec2<u32>,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: MipUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_downsample_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_dims.x || gid.y >= u.dst_dims.y) {
        return;
    }
    let sx0 = min(gid.x * 2u, u.src_dims.x - 1u);
    let sy0 = min(gid.y * 2u, u.src_dims.y - 1u);
    let sx1 = min(sx0 + 1u, u.src_dims.x - 1u);
    let sy1 = min(sy0 + 1u, u.src_dims.y - 1u);

    let a = textureLoad(src_tex, vec2<i32>(i32(sx0), i32(sy0)), 0);
    let b = textureLoad(src_tex, vec2<i32>(i32(sx1), i32(sy0)), 0);
    let c = textureLoad(src_tex, vec2<i32>(i32(sx0), i32(sy1)), 0);
    let d = textureLoad(src_tex, vec2<i32>(i32(sx1), i32(sy1)), 0);

    var out_v: vec4<f32>;
    if (u.mode == 0u) {
        let avg_h = 0.25 * (a.r + b.r + c.r + d.r);
        let avg_n = a.gba + b.gba + c.gba + d.gba;
        let len_sq = dot(avg_n, avg_n);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), avg_n * inverseSqrt(len_sq), len_sq > 1e-6);
        out_v = vec4<f32>(avg_h, n.x, n.y, n.z);
    } else {
        let biome_id = a.r;
        let avg_moist = 0.25 * (a.g + b.g + c.g + d.g);
        let avg_flow = 0.25 * (a.ba + b.ba + c.ba + d.ba);
        out_v = vec4<f32>(biome_id, avg_moist, avg_flow.x, avg_flow.y);
    }

    textureStore(dst_tex, vec2<i32>(gid.xy), out_v);
}
