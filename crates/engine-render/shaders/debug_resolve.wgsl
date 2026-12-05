// Prepended with `common/pbr_brdf.wgsl`.
// Lightweight G-Buffer DebugView Resolve Pass.
// Does NOT read `scene_hdr` so RenderGraph automatically culls `deferred_pbr_pass`
// (and Phase 3/4 Shadows, GI, Lighting, Bloom) whenever a G-Buffer debug view is active!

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

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let alb_a = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb_a.a >= 0.08;
    let debug_mode = style.counts_debug.z;

    if (debug_mode == 1u || debug_mode == 5u || debug_mode == 6u) {
        let raw = mix(style.bg_ambient.rgb, alb_a.rgb, clamp(alb_a.a, 0.0, 1.0));
        return vec4<f32>(raw, 1.0);
    }
    if (debug_mode == 2u) {
        if (!is_fg) { return vec4<f32>(0.02, 0.02, 0.04, 1.0); }
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    }
    if (debug_mode == 3u) {
        if (!is_fg) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        let d = textureLoad(gbuf_depth, px, 0).r;
        let d_norm = clamp((d - cam.params.y) / max(cam.params.z - cam.params.y, 1.0), 0.0, 1.0);
        let vis = pow(1.0 - d_norm, 2.2);
        return vec4<f32>(vis * 0.4, vis * 0.85, vis, 1.0);
    }
    if (debug_mode == 4u) {
        if (!is_fg) { return vec4<f32>(0.02, 0.02, 0.03, 1.0); }
        let mk = textureLoad(gbuf_mat_kind, px, 0).xy;
        return vec4<f32>(kind_debug_color(f32(mk.y)), 1.0);
    }

    if (!is_fg) {
        return vec4<f32>(0.02, 0.02, 0.04, 1.0);
    }

    let pbr = textureLoad(gbuf_pbr, px, 0);
    // 31 = BaseColor (unpremultiplied linear albedo)
    if (debug_mode == 31u) {
        let base = clamp(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(base, 1.0);
    }
    // 32 = Roughness
    if (debug_mode == 32u) {
        let r = f32(pbr.r) / 255.0;
        return vec4<f32>(vec3<f32>(r), 1.0);
    }
    // 33 = Metallic
    if (debug_mode == 33u) {
        let m = f32(pbr.g) / 255.0;
        return vec4<f32>(vec3<f32>(m), 1.0);
    }
    // 34 = Material AO
    if (debug_mode == 34u) {
        let ao = f32(pbr.b) / 255.0;
        return vec4<f32>(vec3<f32>(ao), 1.0);
    }
    // 36 = Shading Model ID
    if (debug_mode == 36u) {
        let sm = pbr.a & 0xFu;
        return vec4<f32>(shading_model_color(sm), 1.0);
    }
    // 37 = PBR Albedo Validator (Unity/UE dielectric luminance range [0.02, 0.90])
    if (debug_mode == 37u) {
        let base = alb_a.rgb / max(alb_a.a, 0.12);
        let metal = f32(pbr.g) / 255.0;
        let lum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (metal < 0.5) {
            if (lum < 0.02) {
                return vec4<f32>(0.18, 0.42, 1.0, 1.0); // Too dark (blue warning)
            }
            if (lum > 0.90) {
                return vec4<f32>(1.0, 0.18, 0.18, 1.0); // Too bright (red warning)
            }
        }
        return vec4<f32>(vec3<f32>(clamp(lum * 0.65 + 0.18, 0.12, 0.85)), 1.0);
    }

    // Fallback: visualize PBR (R=roughness, G=metallic, B=ao)
    return vec4<f32>(f32(pbr.r) / 255.0, f32(pbr.g) / 255.0, f32(pbr.b) / 255.0, 1.0);
}
