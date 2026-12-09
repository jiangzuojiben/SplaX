// Conservative Max-Depth R32Float Hi-Z Pyramid builder for GPU-Driven Two-Phase Occlusion Culling.
// Standard-Z [0, 1] log-linear depth: closer = smaller, background/sky = 1.0 (NEVER ignored!).
// Guarantees zero false occlusion across NPOT viewports and all mip levels.

struct HizBuildUniform {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<uniform> cfg: HizBuildUniform;
@group(0) @binding(1) var src_depth: texture_depth_2d;
@group(0) @binding(2) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_from_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cfg.dst_w || gid.y >= cfg.dst_h) {
        return;
    }
    // Exact conservative NPOT texel span covering EVERY screen pixel mapped into this Hi-Z texel.
    let sx0 = (gid.x * cfg.src_w) / cfg.dst_w;
    let sx1 = min(((gid.x + 1u) * cfg.src_w + cfg.dst_w - 1u) / cfg.dst_w, cfg.src_w);
    let sy0 = (gid.y * cfg.src_h) / cfg.dst_h;
    let sy1 = min(((gid.y + 1u) * cfg.src_h + cfg.dst_h - 1u) / cfg.dst_h, cfg.src_h);

    var max_z = 0.0;
    for (var sy = sy0; sy < sy1; sy = sy + 1u) {
        for (var sx = sx0; sx < sx1; sx = sx + 1u) {
            let d = textureLoad(src_depth, vec2<i32>(i32(sx), i32(sy)), 0);
            max_z = max(max_z, d);
        }
    }
    textureStore(dst_hiz, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(max_z, 0.0, 0.0, 0.0));
}
