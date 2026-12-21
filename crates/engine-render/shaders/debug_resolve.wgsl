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

struct ChemDebugUniform {
    // xy = (origin_x, origin_z), zw = (inv_size_x, inv_size_z)
    bounds: vec4<f32>,
    // x = grid_x, y = grid_z, z = cell_size, w = active (1.0 when field exists)
    grid_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(6) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(7) var<uniform> chem_u: ChemDebugUniform;
@group(0) @binding(8) var chem_heatmap_tex: texture_2d<f32>;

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

fn reconstruct_world_pos_dbg(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    } else {
        view_p = vec3<f32>(
            (ndc_x * 0.5 * vw / fx) * linear_depth,
            (ndc_y * 0.5 * vh / fy) * linear_depth,
            -linear_depth
        );
    }
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn sample_chem_heatmap_bilinear(uv: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let max_c = max(dims - vec2<f32>(1.0), vec2<f32>(0.0));
    let f = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_c;
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(max_c));
    let frac = f - vec2<f32>(i0);
    let c00 = textureLoad(chem_heatmap_tex, i0, 0).rgb;
    let c10 = textureLoad(chem_heatmap_tex, vec2<i32>(i1.x, i0.y), 0).rgb;
    let c01 = textureLoad(chem_heatmap_tex, vec2<i32>(i0.x, i1.y), 0).rgb;
    let c11 = textureLoad(chem_heatmap_tex, i1, 0).rgb;
    return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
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

    // 47 = Chemistry Field Heatmap (8-channel world-space projection + cell grid + 3D normal relief)
    if (debug_mode == 47u) {
        let base = alb_a.rgb / max(alb_a.a, 0.12);
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        let key_dir = normalize(vec3<f32>(0.42, 0.84, 0.34));
        let relief = 0.72 + 0.28 * (dot(n, key_dir) * 0.5 + 0.5);
        let base_lum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (chem_u.grid_params.w < 0.5) {
            return DebugColorOut(vec3<f32>(base_lum * 0.45 + 0.08) * relief, true);
        }
        let d = textureLoad(gbuf_depth, px, 0).r;
        let wp = reconstruct_world_pos_dbg(uv, d);
        let chem_uv = (wp.xz - chem_u.bounds.xy) * chem_u.bounds.zw;
        if (chem_uv.x < 0.0 || chem_uv.x > 1.0 || chem_uv.y < 0.0 || chem_uv.y > 1.0) {
            // Outside chemistry field footprint: dimmed neutral slate with 3D relief
            let out_col = vec3<f32>(0.10, 0.12, 0.16) + vec3<f32>(base_lum * 0.22);
            return DebugColorOut(out_col * relief, true);
        }
        let heat = sample_chem_heatmap_bilinear(chem_uv, chem_u.grid_params.xy);
        // Subtle world-space chemistry cell grid lines + crisp outer footprint border
        let cs = max(chem_u.grid_params.z, 0.05);
        let cell_pos = (wp.xz - chem_u.bounds.xy) / cs;
        let cell_f = abs(fract(cell_pos + 0.5) - 0.5);
        let grid_line = 1.0 - smoothstep(0.0, 0.055, min(cell_f.x, cell_f.y));
        let edge_dist = min(min(chem_uv.x, 1.0 - chem_uv.x), min(chem_uv.y, 1.0 - chem_uv.y));
        let border = 1.0 - smoothstep(0.0, 0.008, edge_dist);
        // Preserve slight 3D albedo silhouette hint on elevated objects (barrels, ice, bridge, dummies)
        let elev_hint = clamp((wp.y - 0.12) * 0.45, 0.0, 0.22);
        var col = mix(heat, vec3<f32>(base_lum * 0.85 + 0.15), elev_hint) * relief;
        col = mix(col, vec3<f32>(0.04, 0.06, 0.09), grid_line * 0.28);
        col = mix(col, vec3<f32>(0.40, 0.92, 1.0), border * 0.85);
        return DebugColorOut(col, true);
    }

    // 48 = LOD Level & Prefix Density Heatmap (Cluster-Tree LOD + Entity LodGroup + Prefix Sparse)
    if (debug_mode == 48u) {
        let mk = textureLoad(gbuf_mat_kind, px, 0).xy;
        let lod_byte = mk.y & 0xFFu;
        let lod_lvl = lod_byte & 7u;
        let is_prefix_sparse = (lod_byte & 8u) != 0u;
        var base_col = vec3<f32>(0.20, 0.77, 0.43); // LOD 0 = Green
        if (lod_lvl == 1u) {
            base_col = vec3<f32>(0.28, 0.64, 0.98); // LOD 1 = Blue
        } else if (lod_lvl == 2u) {
            base_col = vec3<f32>(0.96, 0.78, 0.23); // LOD 2 = Yellow
        } else if (lod_lvl >= 3u) {
            base_col = vec3<f32>(0.93, 0.36, 0.21); // LOD 3+ = Orange-Red
        }
        if (is_prefix_sparse) {
            base_col = mix(base_col, vec3<f32>(0.73, 0.43, 0.96), 0.55); // Prefix Sparse tint = Violet
        }
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        let relief = 0.65 + 0.35 * (dot(n, normalize(vec3<f32>(0.42, 0.84, 0.34))) * 0.5 + 0.5);
        return DebugColorOut(base_col * relief, true);
    }

    // 49 = HLOD Clusters & Proxies (Source vs HLOD0/1/2+ pseudo-colored per proxy instance)
    if (debug_mode == 49u) {
        let mk = textureLoad(gbuf_mat_kind, px, 0).xy;
        let lod_byte = mk.y & 0xFFu;
        let inst_hash_id = (mk.y >> 8u) & 0xFFu;
        let hlod_tier = (lod_byte >> 4u) & 7u;
        var base_col = vec3<f32>(0.45, 0.51, 0.58); // Source Entity = Slate
        if (hlod_tier == 1u) {
            base_col = mix(vec3<f32>(0.25, 0.84, 0.60), kind_debug_color(f32(inst_hash_id + 1u)), 0.30);
        } else if (hlod_tier == 2u) {
            base_col = mix(vec3<f32>(0.98, 0.70, 0.22), kind_debug_color(f32(inst_hash_id + 17u)), 0.30);
        } else if (hlod_tier >= 3u) {
            base_col = mix(vec3<f32>(0.94, 0.32, 0.48), kind_debug_color(f32(inst_hash_id + 37u)), 0.30);
        }
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        let relief = 0.65 + 0.35 * (dot(n, normalize(vec3<f32>(0.42, 0.84, 0.34))) * 0.5 + 0.5);
        return DebugColorOut(base_col * relief, true);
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
