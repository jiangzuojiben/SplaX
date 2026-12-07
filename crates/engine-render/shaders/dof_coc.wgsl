// Depth of Field Pass 1: Signed Circle of Confusion (CoC) Calculation -> Rgba16Float (rgb = src_col, a = coc_px).
// Supports PhysicalLens (thin-lens telephoto/macro) and TiltShift (miniature rotated band).

struct DofUniform {
    lens_params: vec4<f32>,  // x = focus_dist, y = focal_len_m, z = f_stop, w = sensor_h_m
    bokeh_params: vec4<f32>, // x = max_blur_px, y = bokeh_blades, z = highlight_boost, w = near_blur_scale
    tilt_a: vec4<f32>,       // x = center_u, y = center_v, z = cos_angle, w = sin_angle
    tilt_b: vec4<f32>,       // x = half_band_width, y = falloff, z = tilt_max_blur_px, w = far_blur_scale
    dims_flags: vec4<u32>,   // x = target_w, y = target_h, z = mode (0=Off,1=PhysicalLens,2=TiltShift), w = stage
};

@group(0) @binding(0) var<uniform> dof_u: DofUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var gbuf_depth: texture_2d<f32>;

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
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sdims = vec2<i32>(textureDimensions(src_tex, 0));
    let ddims = vec2<i32>(textureDimensions(gbuf_depth, 0));
    let spx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(sdims))), vec2<i32>(0), sdims - vec2<i32>(1));
    let dpx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(ddims))), vec2<i32>(0), ddims - vec2<i32>(1));

    let src_col = textureLoad(src_tex, spx, 0).rgb;
    let depth = textureLoad(gbuf_depth, dpx, 0).r;
    let max_blur = max(dof_u.bokeh_params.x, 0.0);
    let mode = dof_u.dims_flags.z;

    var coc = 0.0;
    if (mode == 1u) {
        let focus_d = max(dof_u.lens_params.x, 0.05);
        let focal_m = clamp(dof_u.lens_params.y, 0.005, 1.0);
        let f_stop = max(dof_u.lens_params.z, 0.2);
        let sensor_h = max(dof_u.lens_params.w, 0.001);
        let denom = max(f_stop * max(focus_d - focal_m, 0.02), 1e-5);
        let coc_m = (focal_m * focal_m / denom) * ((depth - focus_d) / max(depth, 0.05));
        let target_h = f32(max(dof_u.dims_flags.y, 1u));
        let raw_px = (coc_m / sensor_h) * target_h;
        let field_scale = select(dof_u.tilt_b.w, dof_u.bokeh_params.w, raw_px < 0.0);
        coc = clamp(raw_px * field_scale, -max_blur, max_blur);
    } else if (mode == 2u) {
        let delta = in.uv - dof_u.tilt_a.xy;
        let dist = abs(delta.x * (-dof_u.tilt_a.w) + delta.y * dof_u.tilt_a.z);
        let half_band = max(dof_u.tilt_b.x, 0.0);
        let falloff = max(dof_u.tilt_b.y, 1e-3);
        let t = smoothstep(half_band, half_band + falloff, dist);
        coc = clamp(t * dof_u.tilt_b.z, 0.0, max_blur);
    }

    return vec4<f32>(src_col, coc);
}
