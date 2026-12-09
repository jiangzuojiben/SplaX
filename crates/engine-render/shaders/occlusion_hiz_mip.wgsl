// Conservative Max-Depth R32Float Hi-Z Mip-to-Mip 2x2 Downsample (power-of-two chain).

struct HizBuildUniform {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<uniform> cfg: HizBuildUniform;
@group(0) @binding(1) var src_hiz: texture_2d<f32>;
@group(0) @binding(2) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cfg.dst_w || gid.y >= cfg.dst_h) {
        return;
    }
    let x0 = i32(gid.x * 2u);
    let y0 = i32(gid.y * 2u);
    let x1 = min(x0 + 1, i32(cfg.src_w) - 1);
    let y1 = min(y0 + 1, i32(cfg.src_h) - 1);

    let d00 = textureLoad(src_hiz, vec2<i32>(x0, y0), 0).r;
    let d10 = textureLoad(src_hiz, vec2<i32>(x1, y0), 0).r;
    let d01 = textureLoad(src_hiz, vec2<i32>(x0, y1), 0).r;
    let d11 = textureLoad(src_hiz, vec2<i32>(x1, y1), 0).r;
    let max_z = max(max(d00, d10), max(d01, d11));
    textureStore(dst_hiz, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(max_z, 0.0, 0.0, 0.0));
}
