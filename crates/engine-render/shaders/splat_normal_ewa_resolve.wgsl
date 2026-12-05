// Prepended with `common/pbr_brdf.wgsl` (provides `encode_octahedral_normal`).
// Sub-pass 1c: Resolves additive EWA normal & delta-depth accumulators into final `gbuf_normal` & `gbuf_depth`.

@group(0) @binding(0) var gbuf_raw_normal: texture_2d<f32>;
@group(0) @binding(1) var gbuf_raw_depth: texture_2d<f32>;
@group(0) @binding(2) var normal_accum: texture_2d<f32>;
@group(0) @binding(3) var depth_delta_accum: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

struct FsOut {
    @location(0) gbuf_normal: vec2<f32>,
    @location(1) gbuf_depth: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(gbuf_raw_depth, 0));
    let px = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));

    let raw_oct = textureLoad(gbuf_raw_normal, px, 0).xy;
    let raw_d = textureLoad(gbuf_raw_depth, px, 0).r;
    if (raw_d >= 900.0) {
        return FsOut(raw_oct, raw_d);
    }

    let acc_n = textureLoad(normal_accum, px, 0);
    let acc_d = textureLoad(depth_delta_accum, px, 0).xy;

    var out_oct = raw_oct;
    if (acc_n.w > 1e-4 && dot(acc_n.xyz, acc_n.xyz) > 1e-8) {
        out_oct = encode_octahedral_normal(normalize(acc_n.xyz));
    }

    var out_d = raw_d;
    if (acc_d.y > 1e-4) {
        out_d = max(raw_d + acc_d.x / acc_d.y, 1e-4);
    }

    return FsOut(out_oct, out_d);
}
