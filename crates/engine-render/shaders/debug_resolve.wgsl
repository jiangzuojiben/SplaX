// Prepended with `common/pbr_brdf.wgsl`.
// Lightweight G-Buffer DebugView Resolve Pass.
// Does NOT read `scene_hdr` so RenderGraph automatically culls `deferred_pbr_pass`
// (and Phase 3/4 Shadows, GI, Lighting, Bloom) whenever a G-Buffer debug view is active!
// Provides `fs_main_srgb` (hardware *Srgb targets) and `fs_main_linear` (non-sRGB Unorm targets)
// so data-encoded views (Normals, Depth, KindId, Roughness, Metallic, MatAO, ShadingModel, PbrValidator)
// output exact sRGB bytes (e.g. normal 0.5 -> 128, never double-gamma'd to 188).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(6) var gbuf_mat_kind: texture_2d<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct DebugColorOut {
    rgb: vec3<f32>,
    is_srgb_data: bool,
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

fn debug_srgb_to_linear_ch(s: f32) -> f32 {
    let x = clamp(s, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn debug_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        debug_srgb_to_linear_ch(c.r),
        debug_srgb_to_linear_ch(c.g),
        debug_srgb_to_linear_ch(c.b)
    );
}

fn debug_linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn debug_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        debug_linear_to_srgb_ch(c.r),
        debug_linear_to_srgb_ch(c.g),
        debug_linear_to_srgb_ch(c.b)
    );
}

fn encode_debug_output(out_c: DebugColorOut, target_is_srgb: bool) -> vec4<f32> {
    let clamped = clamp(out_c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (target_is_srgb) {
        if (out_c.is_srgb_data) {
            // Pre-invert sRGB OETF so hardware *Srgb write outputs exact data bytes (0.5 -> 128)
            return vec4<f32>(debug_srgb_to_linear(clamped), 1.0);
        }
        return vec4<f32>(clamped, 1.0);
    }
    if (out_c.is_srgb_data) {
        return vec4<f32>(clamped, 1.0);
    }
    return vec4<f32>(debug_linear_to_srgb(clamped), 1.0);
}

fn kind_debug_color(kind: f32) -> vec3<f32> {
    let k = kind * 1.6180339;
    return vec3<f32>(
        fract(sin(k * 12.9898) * 43758.5453),
        fract(sin(k * 78.233) * 43758.5453),
        fract(sin(k * 37.719) * 43758.5453)
    );
}

fn shading_model_color(sm: u32) -> vec3<f32> {
    if (sm == 0u) { return vec3<f32>(0.72, 0.76, 0.82); } // DefaultLit
    if (sm == 1u) { return vec3<f32>(1.00, 0.59, 0.51); } // Subsurface
    if (sm == 2u) { return vec3<f32>(0.33, 0.84, 0.39); } // Foliage
    if (sm == 3u) { return vec3<f32>(0.33, 0.76, 1.00); } // ClearCoat
    if (sm == 4u) { return vec3<f32>(0.86, 0.59, 1.00); } // Cloth
    if (sm == 5u) { return vec3<f32>(1.00, 0.90, 0.35); } // Unlit
    return vec3<f32>(0.43, 0.94, 0.86);                   // VolumetricMedia / other
}

fn eval_gbuffer_debug(uv: vec2<f32>) -> DebugColorOut {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let alb_a = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb_a.a >= 0.08;
    let debug_mode = style.counts_debug.z;

    if (debug_mode == 1u || debug_mode == 5u || debug_mode == 6u) {
        let raw = mix(style.bg_ambient.rgb, alb_a.rgb, clamp(alb_a.a, 0.0, 1.0));
        return DebugColorOut(raw, false);
    }
    if (debug_mode == 2u) {
        if (!is_fg) { return DebugColorOut(vec3<f32>(0.02, 0.02, 0.04), true); }
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        return DebugColorOut(n * 0.5 + 0.5, true);
    }
    if (debug_mode == 3u) {
        if (!is_fg) { return DebugColorOut(vec3<f32>(0.0, 0.0, 0.0), true); }
        let d = textureLoad(gbuf_depth, px, 0).r;
        let d_norm = clamp((d - cam.params.y) / max(cam.params.z - cam.params.y, 1.0), 0.0, 1.0);
        let vis = pow(1.0 - d_norm, 2.2);
        return DebugColorOut(vec3<f32>(vis * 0.4, vis * 0.85, vis), true);
    }
    if (debug_mode == 4u) {
        if (!is_fg) { return DebugColorOut(vec3<f32>(0.02, 0.02, 0.03), true); }
        let mk = textureLoad(gbuf_mat_kind, px, 0).xy;
        return DebugColorOut(kind_debug_color(f32(mk.y)), true);
    }

    if (!is_fg) {
        return DebugColorOut(vec3<f32>(0.02, 0.02, 0.04), true);
    }

    let pbr = textureLoad(gbuf_pbr, px, 0);
    // 31 = BaseColor (unpremultiplied linear albedo)
    if (debug_mode == 31u) {
        let base = clamp(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.0), vec3<f32>(1.0));
        return DebugColorOut(base, false);
    }
    // 32 = Roughness
    if (debug_mode == 32u) {
        let r = f32(pbr.r) / 255.0;
        return DebugColorOut(vec3<f32>(r), true);
    }
    // 33 = Metallic
    if (debug_mode == 33u) {
        let m = f32(pbr.g) / 255.0;
        return DebugColorOut(vec3<f32>(m), true);
    }
    // 34 = Material AO
    if (debug_mode == 34u) {
        let ao = f32(pbr.b) / 255.0;
        return DebugColorOut(vec3<f32>(ao), true);
    }
    // 36 = Shading Model ID
    if (debug_mode == 36u) {
        let sm = pbr.a & 0xFu;
        return DebugColorOut(shading_model_color(sm), true);
    }
    // 37 = PBR Albedo Validator (Unity/UE dielectric luminance range [0.02, 0.90])
    if (debug_mode == 37u) {
        let base = alb_a.rgb / max(alb_a.a, 0.12);
        let metal = f32(pbr.g) / 255.0;
        let lum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (metal < 0.5) {
            if (lum < 0.02) {
                return DebugColorOut(vec3<f32>(0.18, 0.42, 1.0), true); // Too dark (blue warning)
            }
            if (lum > 0.90) {
                return DebugColorOut(vec3<f32>(1.0, 0.18, 0.18), true); // Too bright (red warning)
            }
        }
        return DebugColorOut(vec3<f32>(clamp(lum * 0.65 + 0.18, 0.12, 0.85)), true);
    }

    // Fallback: visualize PBR (R=roughness, G=metallic, B=ao)
    return DebugColorOut(vec3<f32>(f32(pbr.r) / 255.0, f32(pbr.g) / 255.0, f32(pbr.b) / 255.0), true);
}

@fragment
fn fs_main_srgb(in: VsOut) -> @location(0) vec4<f32> {
    return encode_debug_output(eval_gbuffer_debug(in.uv), true);
}

@fragment
fn fs_main_linear(in: VsOut) -> @location(0) vec4<f32> {
    return encode_debug_output(eval_gbuffer_debug(in.uv), false);
}
