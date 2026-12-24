// Compute mipmap downsampler for shared `GpuTerrainField` (`Rgba16Float`).
// Mode 0: height + world normal (area-conserving polyphase average + renormalized normal).
// Mode 1: biome/moisture/flow (polyphase average for moisture & flow, discrete nearest center biome id).
// Handles both even (2-tap) and odd (3-tap polyphase, e.g. 193 -> 96) dimensions without dropping border texels.

struct MipUniform {
    src_dims: vec2<u32>,
    dst_dims: vec2<u32>,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct AxisTaps {
    i0: i32,
    i1: i32,
    i2: i32,
    w0: f32,
    w1: f32,
    w2: f32,
    count: u32,
};

@group(0) @binding(0) var<uniform> u: MipUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;

fn build_axis_taps(j: u32, src_d: u32, dst_d: u32) -> AxisTaps {
    if (src_d <= 1u) {
        return AxisTaps(0, 0, 0, 1.0, 0.0, 0.0, 1u);
    }
    let last = src_d - 1u;
    let s0 = min(j * 2u, last);
    let s1 = min(s0 + 1u, last);
    if ((src_d & 1u) == 0u) {
        return AxisTaps(i32(s0), i32(s1), i32(s1), 0.5, 0.5, 0.0, 2u);
    }
    let s2 = min(s0 + 2u, last);
    let inv_s = 1.0 / f32(src_d);
    let w0 = f32(dst_d - j) * inv_s;
    let w1 = f32(dst_d) * inv_s;
    let w2 = f32(j + 1u) * inv_s;
    return AxisTaps(i32(s0), i32(s1), i32(s2), w0, w1, w2, 3u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_downsample_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_dims.x || gid.y >= u.dst_dims.y) {
        return;
    }

    let xt = build_axis_taps(gid.x, u.src_dims.x, u.dst_dims.x);
    let yt = build_axis_taps(gid.y, u.src_dims.y, u.dst_dims.y);

    var xs = array<i32, 3>(xt.i0, xt.i1, xt.i2);
    var ys = array<i32, 3>(yt.i0, yt.i1, yt.i2);
    var wx = array<f32, 3>(xt.w0, xt.w1, xt.w2);
    var wy = array<f32, 3>(yt.w0, yt.w1, yt.w2);

    var out_v: vec4<f32>;
    if (u.mode == 0u) {
        var avg_h = 0.0;
        var avg_n = vec3<f32>(0.0);
        for (var ty: u32 = 0u; ty < yt.count; ty = ty + 1u) {
            let py = ys[ty];
            let fy = wy[ty];
            for (var tx: u32 = 0u; tx < xt.count; tx = tx + 1u) {
                let w = wx[tx] * fy;
                let s = textureLoad(src_tex, vec2<i32>(xs[tx], py), 0);
                avg_h = avg_h + w * s.r;
                avg_n = avg_n + w * s.gba;
            }
        }
        let len_sq = dot(avg_n, avg_n);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), avg_n * inverseSqrt(len_sq), len_sq > 1e-6);
        out_v = vec4<f32>(avg_h, n.x, n.y, n.z);
    } else {
        var avg_moist = 0.0;
        var avg_flow = vec2<f32>(0.0);
        for (var ty: u32 = 0u; ty < yt.count; ty = ty + 1u) {
            let py = ys[ty];
            let fy = wy[ty];
            for (var tx: u32 = 0u; tx < xt.count; tx = tx + 1u) {
                let w = wx[tx] * fy;
                let s = textureLoad(src_tex, vec2<i32>(xs[tx], py), 0);
                avg_moist = avg_moist + w * s.g;
                avg_flow = avg_flow + w * s.ba;
            }
        }
        let cx = select(xt.i0, xt.i1, xt.count == 3u);
        let cy = select(yt.i0, yt.i1, yt.count == 3u);
        let biome_id = textureLoad(src_tex, vec2<i32>(cx, cy), 0).r;
        out_v = vec4<f32>(biome_id, avg_moist, avg_flow.x, avg_flow.y);
    }

    textureStore(dst_tex, vec2<i32>(gid.xy), out_v);
}
