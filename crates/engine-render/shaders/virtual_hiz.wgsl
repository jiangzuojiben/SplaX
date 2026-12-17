// Virtual-Resolution Hierarchical Min/Max Linear-Depth Pyramid (Rg32Float: .x = min_depth, .y = max_depth).
// Rendered via fullscreen passes so Rg32Float keeps full f32 depth precision under WebGPU core limits.

@group(0) @binding(0) var src_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_hiz_base(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_tex, 0));
    let px = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let d = textureLoad(src_tex, px, 0).r;
    return vec4<f32>(d, d, 0.0, 0.0);
}

@fragment
fn fs_hiz_down(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<i32>(textureDimensions(src_tex, 0));
    let base = vec2<i32>(floor(in.pos.xy)) * 2;

    let p00 = clamp(base + vec2<i32>(0, 0), vec2<i32>(0), src_dims - vec2<i32>(1));
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), src_dims - vec2<i32>(1));
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), src_dims - vec2<i32>(1));
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), src_dims - vec2<i32>(1));

    let d00 = textureLoad(src_tex, p00, 0).rg;
    let d10 = textureLoad(src_tex, p10, 0).rg;
    let d01 = textureLoad(src_tex, p01, 0).rg;
    let d11 = textureLoad(src_tex, p11, 0).rg;

    let min_d = min(min(d00.x, d10.x), min(d01.x, d11.x));

    // Preserve tight foreground max depth (ignore background sentinel >= 50000.0 if any foreground hit exists)
    var max_fg = 0.0;
    var has_fg = false;
    if (d00.y < 50000.0) { max_fg = max(max_fg, d00.y); has_fg = true; }
    if (d10.y < 50000.0) { max_fg = max(max_fg, d10.y); has_fg = true; }
    if (d01.y < 50000.0) { max_fg = max(max_fg, d01.y); has_fg = true; }
    if (d11.y < 50000.0) { max_fg = max(max_fg, d11.y); has_fg = true; }

    let max_d = select(61440.0, max_fg, has_fg);
    return vec4<f32>(min_d, max_d, 0.0, 0.0);
}
