// ═══════════════════════════════════════════════════════════════════════════════
// Unreal Engine 5.9 Reference PBR Microfacet BRDF & G-Buffer Packing Library
// Ported from UE 5.9: BRDF.ush, ShadingCommon.ush, ShadingModels.ush,
// ShadingEnergyConservation.ush, DeferredShadingCommon.ush, OctahedralCommon.ush
// ═══════════════════════════════════════════════════════════════════════════════

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

const SHADING_UNLIT: u32 = 0u;
const SHADING_DEFAULT_LIT: u32 = 1u;
const SHADING_SUBSURFACE: u32 = 2u;
const SHADING_TWOSIDED_FOLIAGE: u32 = 3u;
const SHADING_CLEAR_COAT: u32 = 4u;
const SHADING_CLOTH: u32 = 5u;
const SHADING_VOLUMETRIC_MEDIA: u32 = 6u;

const SPLAT_KIND_VOLUMETRIC_MEDIA_BIT: u32 = 0x8000u;
const INSTANCE_FLAG_PER_SPLAT_MAT: u32 = 16u;
const INSTANCE_FLAG_VOLUMETRIC_MEDIA: u32 = 32u;
const INSTANCE_FLAG_NO_SHADOW: u32 = 128u;
const INSTANCE_FLAG_OCT12_NORMALS: u32 = 256u;
const INSTANCE_FLAG_NO_GI: u32 = 2048u;
const INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT: u32 = 12u;
const INSTANCE_FLAG_DYNAMIC_SURFACE: u32 = 16384u;
const INSTANCE_ALPHA_OVERRIDE_DEFAULT: u32 = 0u;
const INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER: u32 = 1u;
const INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT: u32 = 2u;
const INSTANCE_ALPHA_OVERRIDE_OPAQUE: u32 = 3u;

const ALPHA_MODE_AUTO: u32 = 0u;
const ALPHA_MODE_OPAQUE: u32 = 1u;
const ALPHA_MODE_MASK: u32 = 2u;
const ALPHA_MODE_BAYER_DITHER: u32 = 3u;
const ALPHA_MODE_TRANSLUCENT: u32 = 4u;

const PROJ_FLAG_BAYER_ALPHA: u32 = 1u << 15u;
const PROJ_FLAG_VOLUMETRIC_MEDIA: u32 = 1u << 19u;
const PROJ_FLAG_TINT_OVERRIDDEN: u32 = 1u << 20u;
const PROJ_FLAG_TRANSLUCENT_BLEND: u32 = 1u << 31u;

struct MaterialGpu {
    base_color_opacity: vec4<f32>, // xyz = linear base_color, w = opacity
    pbr_params: vec4<f32>,         // x = metallic, y = roughness, z = specular, w = ao
    emissive_sss: vec4<f32>,       // xyz = HDR linear emissive, w = subsurface_opacity / fuzz
    packed_ext: vec4<u32>,         // x = sss_rgb24 | shading_model:4 | palette_mode:2 | flags:2
                                   // y = cc:8 | cc_rough:8 | footprint:4 | ramp_id:4 | shadow_flags:8
                                   // z = outline_group_id:16 | ext_flags:16
                                   // w = reserved
};

const MAT_ID_NEUTRAL_SURFACE: u32 = 0xFFFFFFFFu;

fn neutral_default_material() -> MaterialGpu {
    var m: MaterialGpu;
    m.base_color_opacity = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    m.pbr_params = vec4<f32>(0.0, 0.5, 0.5, 1.0);
    m.emissive_sss = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    // SHADING_DEFAULT_LIT (1u << 24), footprint = HardDisc (2u << 16)
    m.packed_ext = vec4<u32>(1u << 24u, 2u << 16u, 0u, 0u);
    return m;
}

fn pbr_pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn pbr_srgb_to_linear_u8(v: u32) -> f32 {
    let s = f32(v & 0xFFu) / 255.0;
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn unpack_material_sss_color(mat: MaterialGpu) -> vec3<f32> {
    let bits = mat.packed_ext.x;
    return vec3<f32>(
        pbr_srgb_to_linear_u8(bits & 0xFFu),
        pbr_srgb_to_linear_u8((bits >> 8u) & 0xFFu),
        pbr_srgb_to_linear_u8((bits >> 16u) & 0xFFu)
    );
}

fn unpack_material_shading_model(mat: MaterialGpu) -> u32 {
    return (mat.packed_ext.x >> 24u) & 0xFu;
}

fn unpack_material_palette_mode(mat: MaterialGpu) -> u32 {
    return (mat.packed_ext.x >> 28u) & 0x3u;
}

fn unpack_material_alpha_mode(mat: MaterialGpu) -> u32 {
    let ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    return (ext_flags >> 1u) & 0x7u;
}

fn unpack_material_alpha_cutoff(mat: MaterialGpu) -> f32 {
    let ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    return f32((ext_flags >> 4u) & 0xFFu) * (1.0 / 255.0);
}

fn resolve_splat_alpha_mode(
    inst_flags: u32,
    mat: MaterialGpu,
    raw_opacity: f32,
    pixel_override: u32
) -> u32 {
    let inst_ov = (inst_flags >> INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT) & 0x3u;
    if (inst_ov == INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER) {
        return ALPHA_MODE_BAYER_DITHER;
    }
    if (inst_ov == INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT) {
        return ALPHA_MODE_TRANSLUCENT;
    }
    if (inst_ov == INSTANCE_ALPHA_OVERRIDE_OPAQUE) {
        return ALPHA_MODE_OPAQUE;
    }
    let mat_mode = unpack_material_alpha_mode(mat);
    if (mat_mode != ALPHA_MODE_AUTO) {
        return mat_mode;
    }
    if (pixel_override != 0u) {
        return ALPHA_MODE_BAYER_DITHER;
    }
    if (raw_opacity < 0.90) {
        return ALPHA_MODE_TRANSLUCENT;
    }
    return ALPHA_MODE_OPAQUE;
}

// IEEE RGB9E5 shared-exponent HDR packing (9-bit mantissa/channel, 5-bit exponent, range [0, 65408]).
// Used to store pre-shaded specular HDR radiance inside `ProjectedSplat.entity_meta.z` with zero extra buffers.
fn pbr_pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let rgb = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(max(rgb.r, rgb.g), rgb.b);
    if (max_c <= 1e-7) {
        return 0u;
    }
    let exp_raw = i32(floor(log2(max_c))) + 16;
    var exp_s = clamp(exp_raw, 0, 31);
    let denom = exp2(f32(exp_s - 24));
    let max_m = floor(max_c / denom + 0.5);
    if (max_m >= 512.0 && exp_s < 31) {
        exp_s = exp_s + 1;
    }
    let scale = 1.0 / exp2(f32(exp_s - 24));
    let r9 = min(u32(floor(rgb.r * scale + 0.5)), 511u);
    let g9 = min(u32(floor(rgb.g * scale + 0.5)), 511u);
    let b9 = min(u32(floor(rgb.b * scale + 0.5)), 511u);
    return r9 | (g9 << 9u) | (b9 << 18u) | (u32(exp_s) << 27u);
}

fn pbr_unpack_rgb9e5(bits: u32) -> vec3<f32> {
    if (bits == 0u) {
        return vec3<f32>(0.0);
    }
    let exp_s = i32((bits >> 27u) & 31u);
    let scale = exp2(f32(exp_s - 24));
    let r = f32(bits & 511u) * scale;
    let g = f32((bits >> 9u) & 511u) * scale;
    let b = f32((bits >> 18u) & 511u) * scale;
    return vec3<f32>(r, g, b);
}

fn unpack_material_clear_coat(mat: MaterialGpu) -> vec2<f32> {
    let cc = f32(mat.packed_ext.y & 0xFFu) / 255.0;
    let cc_rough = max(f32((mat.packed_ext.y >> 8u) & 0xFFu) / 255.0, 0.02);
    return vec2<f32>(cc, cc_rough);
}

// ─── Octahedral Unit Normal Encoding (UE 5.9 OctahedralCommon.ush:18-34) ──────

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

fn encode_octahedral_normal(n_in: vec3<f32>) -> vec2<f32> {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-6);
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z <= 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return p;
}

fn decode_octahedral_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    return normalize(v);
}

// ─── Core Microfacet BRDF (UE 5.9 BRDF.ush & ShadingCommon.ush) ───────────────

fn dielectric_specular_to_f0(specular: f32) -> f32 {
    return 0.08 * specular;
}

// GGX / Trowbridge-Reitz NDF (BRDF.ush:311-315)
fn d_ggx(a2: f32, NoH: f32) -> f32 {
    let d = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

// Heitz Correlated Smith-GGX Visibility Approximation (BRDF.ush:373-379)
fn vis_smith_joint_approx(a2: f32, NoV: f32, NoL: f32) -> f32 {
    let a = sqrt(a2);
    let vis_v = NoL * (NoV * (1.0 - a) + a);
    let vis_l = NoV * (NoL * (1.0 - a) + a);
    return 0.5 / max(vis_v + vis_l, 1e-6);
}

// Schlick Fresnel with UE 5.9 micro-occlusion cavity F90 (BRDF.ush:403-410)
fn f_schlick(f0: vec3<f32>, f90: f32, VoH: f32) -> vec3<f32> {
    let fc = pbr_pow5(1.0 - VoH);
    return vec3<f32>(f90) * fc + (1.0 - fc) * f0;
}

fn diffuse_lambert(diffuse_color: vec3<f32>) -> vec3<f32> {
    return diffuse_color * INV_PI;
}

// UE 5.9 Energy-Preserving Oren-Nayar Diffuse (Portsmouth 2025, BRDF.ush:213-250)
fn diffuse_eon(diffuse_color: vec3<f32>, roughness: f32, NoV: f32, NoL: f32, VoL: f32) -> vec3<f32> {
    let r = clamp(roughness * 0.4, 0.0, 1.0);
    let s = VoL - NoL * NoV;
    let stinv = select(s, s / max(max(NoL, NoV), 1e-4), s > 0.0);
    let af = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * r);
    let f_ss = diffuse_color * (af * INV_PI * (1.0 + r * stinv));
    let g_v = 0.0571085289 * NoV + 0.491881867 * NoV * NoV - 0.332181442 * NoV * NoV * NoV + 0.0714429953 * NoV * NoV * NoV * NoV;
    let g_l = 0.0571085289 * NoL + 0.491881867 * NoL * NoL - 0.332181442 * NoL * NoL * NoL + 0.0714429953 * NoL * NoL * NoL * NoL;
    let e_v = af * (1.0 + r * g_v);
    let e_l = af * (1.0 + r * g_l);
    let avg_e = af * (1.0 + r * (2.0 / 3.0 - 28.0 / (15.0 * PI)));
    let rho_ms = (diffuse_color * diffuse_color) * (avg_e / max(vec3<f32>(1.0) - diffuse_color * (1.0 - avg_e), vec3<f32>(1e-4)));
    let f_ms = rho_ms * INV_PI * max(1.0 - e_v, 0.0) * max(1.0 - e_l, 0.0) / max(1.0 - avg_e, 1e-4);
    return max(f_ss + f_ms, vec3<f32>(0.0));
}

// Inverted GGX & Cloth visibility for Velvet/Cloth fuzz (UE 5.9 BRDF.ush: D_InvGGX)
fn d_inv_ggx(a2: f32, NoH: f32) -> f32 {
    let a = 4.0;
    let d = (NoH - a2 * NoH) * NoH + a2;
    let ratio = a2 / max(d, 1e-5);
    return rcp_safe(PI * (1.0 + a * a2)) * (1.0 + a * ratio * ratio);
}

fn rcp_safe(x: f32) -> f32 {
    return 1.0 / max(x, 1e-6);
}

fn vis_cloth(NoV: f32, NoL: f32) -> f32 {
    return rcp_safe(4.0 * (NoL + NoV - NoL * NoV));
}

// Lazarov 2013 EnvBRDFApprox (LUT-free IBL specular split-sum fit, BRDF.ush:610-637)
fn env_brdf_approx(f0: vec3<f32>, roughness: f32, NoV: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    let f90 = clamp(50.0 * f0.g, 0.0, 1.0);
    return f0 * ab.x + vec3<f32>(f90) * ab.y;
}

// Multi-Scattering Energy Conservation (UE 5.9 ShadingEnergyConservationTemplate.ush)
struct EnergyTerms {
    w_multiscatter: vec3<f32>,
    diffuse_preserve: f32,
};

fn compute_energy_conservation(f0: vec3<f32>, f90: f32, roughness: f32, NoV: f32) -> EnergyTerms {
    let r = clamp(roughness, 0.04, 1.0);
    let c = clamp(NoV, 1e-4, 1.0);
    let e_dir = 1.0 - clamp(pow(r, c / max(r, 1e-4)) * ((r * c + 0.0266916) / (0.466495 + c)), 0.0, 0.999);
    let ef = pbr_pow5(1.0 - c) * pow(2.36651 * pow(c, 4.7703 * r) + 0.0387332, r);
    let w_ms = vec3<f32>(1.0) + f0 * ((1.0 - e_dir) / max(e_dir, 1e-4));
    let e_spec = w_ms * (vec3<f32>(e_dir) * f0 + vec3<f32>(ef) * (vec3<f32>(f90) - f0));
    let e_spec_lum = clamp(dot(e_spec, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    return EnergyTerms(w_ms, 1.0 - e_spec_lum);
}

// Jimenez 2016 Multi-Bounce AO (DeferredShadingCommon.ush:1452-1458)
fn ao_multi_bounce(base_color: vec3<f32>, ao: f32) -> vec3<f32> {
    let a = 2.0404 * base_color - vec3<f32>(0.3324);
    let b = -4.7951 * base_color + vec3<f32>(0.6417);
    let c = 2.7552 * base_color + vec3<f32>(0.6903);
    return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

// ─── Unified UE 5.9 Shading Model Evaluator (non-fallthrough for WebGPU) ─────

struct SurfacePbr {
    base_color: vec3<f32>,
    diffuse_color: vec3<f32>,
    f0: vec3<f32>,
    f90: f32,
    metallic: f32,
    roughness: f32,
    ao: f32,
    shading_model: u32,
    clear_coat: f32,
    clear_coat_roughness: f32,
    subsurface_color: vec3<f32>,
    subsurface_opacity: f32,
};

struct DirectLighting {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
    transmission: vec3<f32>,
};

fn build_surface_pbr(
    albedo: vec3<f32>,
    roughness_in: f32,
    metallic_in: f32,
    ao_in: f32,
    shading_model: u32,
    mat: MaterialGpu
) -> SurfacePbr {
    let metallic = clamp(metallic_in, 0.0, 1.0);
    let roughness = clamp(roughness_in, 0.04, 1.0);
    let specular = clamp(mat.pbr_params.z, 0.0, 1.0);
    let f0_diel = vec3<f32>(dielectric_specular_to_f0(specular));
    let f0 = mix(f0_diel, albedo, metallic);
    let f90 = clamp(50.0 * f0.g, 0.0, 1.0);
    let diffuse_color = albedo * (1.0 - metallic);
    let cc = unpack_material_clear_coat(mat);
    let sss_col = unpack_material_sss_color(mat);
    return SurfacePbr(
        albedo,
        diffuse_color,
        f0,
        f90,
        metallic,
        roughness,
        clamp(ao_in, 0.0, 1.0),
        shading_model,
        cc.x,
        cc.y,
        sss_col,
        mat.emissive_sss.w
    );
}

struct SurfaceViewCache {
    NoV: f32,
    a: f32,
    a2: f32,
    cc_a2: f32,
    energy_w_ms: vec3<f32>,
    energy_diff_preserve: f32,
    eon_r: f32,
    eon_af: f32,
    eon_one_minus_ev: f32,
    eon_ms_coeff: vec3<f32>,
};

// Precompute all view-only PBR, Multi-Scattering Energy Conservation (3x pow!), and EON diffuse
// terms ONCE per pixel instead of repeating them for the Sun + every clustered local light.
fn prepare_surface_view_cache(s: SurfacePbr, n: vec3<f32>, v: vec3<f32>) -> SurfaceViewCache {
    let NoV = clamp(abs(dot(n, v)) + 1e-5, 1e-5, 1.0);
    let a = s.roughness * s.roughness;
    let a2 = max(a * a, 1e-5);
    let cc_a = s.clear_coat_roughness * s.clear_coat_roughness;
    let cc_a2 = max(cc_a * cc_a, 1e-5);
    let energy = compute_energy_conservation(s.f0, s.f90, s.roughness, NoV);

    let r = clamp(s.roughness * 0.4, 0.0, 1.0);
    let af = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * r);
    let nv2 = NoV * NoV;
    let g_v = 0.0571085289 * NoV + 0.491881867 * nv2 - 0.332181442 * nv2 * NoV + 0.0714429953 * nv2 * nv2;
    let e_v = af * (1.0 + r * g_v);
    let avg_e = af * (1.0 + r * (2.0 / 3.0 - 28.0 / (15.0 * PI)));
    let rho_ms = (s.diffuse_color * s.diffuse_color)
        * (avg_e / max(vec3<f32>(1.0) - s.diffuse_color * (1.0 - avg_e), vec3<f32>(1e-4)));
    let one_minus_ev = max(1.0 - e_v, 0.0);
    let ms_coeff = rho_ms * (INV_PI * one_minus_ev / max(1.0 - avg_e, 1e-4));

    return SurfaceViewCache(
        NoV,
        a,
        a2,
        cc_a2,
        energy.w_multiscatter,
        energy.diffuse_preserve,
        r,
        af,
        one_minus_ev,
        ms_coeff
    );
}

fn diffuse_eon_cached(
    diffuse_color: vec3<f32>,
    vc: SurfaceViewCache,
    NoL: f32,
    VoL: f32
) -> vec3<f32> {
    let s = VoL - NoL * vc.NoV;
    let stinv = select(s, s / max(max(NoL, vc.NoV), 1e-4), s > 0.0);
    let f_ss = diffuse_color * (vc.eon_af * INV_PI * (1.0 + vc.eon_r * stinv));
    let nl2 = NoL * NoL;
    let g_l = 0.0571085289 * NoL + 0.491881867 * nl2 - 0.332181442 * nl2 * NoL + 0.0714429953 * nl2 * nl2;
    let e_l = vc.eon_af * (1.0 + vc.eon_r * g_l);
    let f_ms = vc.eon_ms_coeff * max(1.0 - e_l, 0.0);
    return max(f_ss + f_ms, vec3<f32>(0.0));
}

fn eval_ue5_direct_bxdf_cached(
    s: SurfacePbr,
    vc: SurfaceViewCache,
    n: vec3<f32>,
    v: vec3<f32>,
    l_diff: vec3<f32>,
    l_spec: vec3<f32>,
    spec_a2_light: f32
) -> DirectLighting {
    if (s.shading_model == SHADING_UNLIT) {
        return DirectLighting(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    }

    let NoL_raw = dot(n, l_diff);
    let NoL_diff = max(NoL_raw, 0.0);
    let NoL_spec = max(dot(n, l_spec), 0.0);
    let VoL_diff = dot(v, l_diff);

    let h_raw = l_spec + v;
    let h_len_sq = dot(h_raw, h_raw);
    var NoH = 0.0;
    var VoH = 0.0;
    if (h_len_sq > 1e-6) {
        let h = h_raw * inverseSqrt(h_len_sq);
        NoH = clamp(dot(n, h), 0.0, 1.0);
        VoH = clamp(dot(v, h), 0.0, 1.0);
    }

    let a2_spec = clamp(vc.a2 + spec_a2_light, 1e-5, 1.0);
    let spec_energy_norm = vc.a2 / a2_spec;

    let base_diff = diffuse_eon_cached(s.diffuse_color, vc, NoL_diff, VoL_diff) * vc.energy_diff_preserve;
    let base_spec = (d_ggx(a2_spec, NoH) * spec_energy_norm * vis_smith_joint_approx(a2_spec, vc.NoV, NoL_spec))
        * f_schlick(s.f0, s.f90, VoH)
        * vc.energy_w_ms;

    switch (s.shading_model) {
        case SHADING_CLEAR_COAT: {
            let cc = clamp(s.clear_coat, 0.0, 1.0);
            let cc_a2_spec = clamp(vc.cc_a2 + spec_a2_light, 1e-5, 1.0);
            let cc_energy_norm = vc.cc_a2 / cc_a2_spec;
            let f_cc = f_schlick(vec3<f32>(0.04), 1.0, VoH);
            let spec_cc = (d_ggx(cc_a2_spec, NoH) * cc_energy_norm * vis_smith_joint_approx(cc_a2_spec, vc.NoV, NoL_spec)) * f_cc * cc;
            let coat_atten = 1.0 - cc * f_cc.x;
            return DirectLighting(
                base_diff * NoL_diff * coat_atten,
                (base_spec * coat_atten * coat_atten + spec_cc) * NoL_spec,
                vec3<f32>(0.0)
            );
        }
        case SHADING_SUBSURFACE: {
            let opacity = clamp(s.subsurface_opacity, 0.0, 1.0);
            let in_scatter = pow(clamp(dot(l_diff, -v), 0.0, 1.0), 12.0) * mix(3.0, 0.1, opacity);
            let wrapped = pow(clamp((NoL_raw + 0.5) / 1.5, 0.0, 1.0), 1.5) * (2.5 / 1.5);
            let back_scatter = s.ao * mix(1.0, wrapped, opacity) * (0.5 * INV_PI);
            let trans = s.subsurface_color * (in_scatter * 0.25 + back_scatter);
            return DirectLighting(base_diff * NoL_diff, base_spec * NoL_spec, trans);
        }
        case SHADING_TWOSIDED_FOLIAGE: {
            let wrap_nol = clamp((-NoL_raw + 0.5) / 2.25, 0.0, 1.0);
            let scatter = d_ggx(0.36, clamp(-VoL_diff, 0.0, 1.0));
            let trans = s.subsurface_color * (wrap_nol * (0.25 + scatter * 0.35)) * s.subsurface_opacity;
            return DirectLighting(base_diff * NoL_diff, base_spec * NoL_spec, trans);
        }
        case SHADING_CLOTH: {
            let cloth_weight = clamp(s.subsurface_opacity, 0.0, 1.0);
            let f_cloth = f_schlick(s.subsurface_color, 1.0, VoH);
            let spec_cloth = (d_inv_ggx(vc.a2, NoH) * vis_cloth(vc.NoV, NoL_spec)) * f_cloth;
            let spec = mix(base_spec, spec_cloth, cloth_weight);
            return DirectLighting(base_diff * NoL_diff, spec * NoL_spec, vec3<f32>(0.0));
        }
        default: {
            return DirectLighting(base_diff * NoL_diff, base_spec * NoL_spec, vec3<f32>(0.0));
        }
    }
}

fn eval_ue5_direct_bxdf_area(
    s: SurfacePbr,
    n: vec3<f32>,
    v: vec3<f32>,
    l_diff: vec3<f32>,
    l_spec: vec3<f32>,
    spec_a2_light: f32
) -> DirectLighting {
    let vc = prepare_surface_view_cache(s, n, v);
    return eval_ue5_direct_bxdf_cached(s, vc, n, v, l_diff, l_spec, spec_a2_light);
}

fn eval_ue5_direct_bxdf(s: SurfacePbr, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> DirectLighting {
    return eval_ue5_direct_bxdf_area(s, n, v, l, l, 0.0);
}
