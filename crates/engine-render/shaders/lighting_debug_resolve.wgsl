// Surgical Lighting/AO/GI/Reflections DebugView Resolve Pass.
// Reads ONLY `gbuf_albedo` + the single requested diagnostic target (`src_tex`) so RenderGraph
// automatically culls all unrelated lighting/AO/GI/SSR passes!

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> style: StyleUniform;
@group(0) @binding(1) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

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
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let alb = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb.a >= 0.08;
    let mode = style.counts_debug.z;
    let val = textureLoad(src_tex, px, 0);

    // 11..=16 = Smolder & Volumetric Gaussian Diagnostics (render over sky background too!)
    if (mode >= 11u && mode <= 16u) {
        return vec4<f32>(clamp(val.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    if (!is_fg) {
        return vec4<f32>(0.02, 0.02, 0.04, 1.0);
    }
    // 7 = Shadows (`direct_hdr.a` = sun_shadow_vis)
    if (mode == 7u) {
        let vis = clamp(val.a, 0.0, 1.0);
        return vec4<f32>(vec3<f32>(vis), 1.0);
    }
    // 8 = AO (`ao_bent.w` = CombinedAO)
    if (mode == 8u) {
        let ao = clamp(val.w, 0.0, 1.0);
        return vec4<f32>(vec3<f32>(ao), 1.0);
    }
    // 9 = IndirectGi / 10 = Reflections (HDR Reinhard display visualization)
    let hdr = max(val.rgb, vec3<f32>(0.0));
    let mapped = hdr / (vec3<f32>(1.0) + hdr);
    return vec4<f32>(mapped, 1.0);
}
