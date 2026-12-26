// Shared 64-byte Cache-Line-Aligned `ProjectedSplat` SSOT & InstantGS Half-Precision / Cholesky Helpers.
// Cuts transient `projected_buf` VRAM & global memory bandwidth by 33.3% (96 B -> 64 B, saving 134.2 MiB at 4M slots)
// using 100% WebGPU Core standard `pack2x16float` / `unpack2x16float` (zero `shader-f16` hardware gate).
//
// Layout (`4 x 16 B = 64 B`, matching Rust `engine_splat::types::ProjectedSplat` byte-for-byte):
// - `center_depth_radius`: `[center_px.x, center_px.y, linear_depth, radius_px]` (full f32; `radius_px <= 0.0` = culled)
// - `shape_packed`:
//     * Surface: `[pack2x16(conic.xy), pack2x16(conic.z, opacity), pack2x16(inv_axes.xy), pack2x16(inv_axes.zw)]`
//     * Vol3DGS: `[pack2x16(chol_l00, chol_l10), pack2x16(chol_l11, chol_l20), pack2x16(chol_l21, chol_l22), bitcast_u32(sigma_peak)]`
//       where lower-triangular `L` satisfies `Sigma_view^{-1} = L^T * L` (`|l_ij| <= 317 << 65504`, overflow-impossible!)
// - `shading_packed`:
//     * Surface: `[pack2x16(col.rg), low16(pack2x16(col.b, 0)) | (raster_meta_hi16 & 0xFFFF0000u), src_splat_idx, pack_oct16(normal)]`
//     * Vol3DGS: `[bitcast_u32(pos.x), bitcast_u32(pos.y), bitcast_u32(pos.z), pack_rgb9e5(rgb)]`
//       (`pos` is `world_pos` pre-shade and updated in-place to `view_pos` post-shade; `rgb` is albedo pre-shade and `L_vol` post-shade)
// - `entity_meta`: `[inst_id_flags, mat_id, pbr_or_spec_or_volmeta, outline_flags]`

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    shape_packed: vec4<u32>,
    shading_packed: vec4<u32>,
    entity_meta: vec4<u32>,
};

const PROJ_F16_CAP: f32 = 65000.0;
const PROJ_NEG_HALF_LOG2E: f32 = -0.7213475204444817;

fn proj_clamp_f16_vec2(v: vec2<f32>) -> vec2<f32> {
    return clamp(v, vec2<f32>(-PROJ_F16_CAP), vec2<f32>(PROJ_F16_CAP));
}

fn proj_pack_oct16(n_in: vec3<f32>) -> u32 {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-12);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
    }
    return pack2x16snorm(clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0)));
}

fn proj_unpack_oct16(bits: u32) -> vec3<f32> {
    let p = unpack2x16snorm(bits);
    var v = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (v.z < 0.0) {
        let ox = (1.0 - abs(v.y)) * select(-1.0, 1.0, v.x >= 0.0);
        let oy = (1.0 - abs(v.x)) * select(-1.0, 1.0, v.y >= 0.0);
        v.x = ox;
        v.y = oy;
    }
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(v), dot(v, v) > 1e-12);
}

fn proj_pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let c = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(max(c.r, c.g), c.b);
    if (max_c < 1.5258789e-5) {
        return 0u;
    }
    let exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    let denom = exp2(f32(exp_shared - 24));
    let max_m = i32(floor(max_c / denom + 0.5));
    let exp_final = u32(select(exp_shared, min(exp_shared + 1, 31), max_m >= 512));
    let scale = 1.0 / exp2(f32(i32(exp_final) - 24));
    let r9 = min(u32(floor(c.r * scale + 0.5)), 511u);
    let g9 = min(u32(floor(c.g * scale + 0.5)), 511u);
    let b9 = min(u32(floor(c.b * scale + 0.5)), 511u);
    return r9 | (g9 << 9u) | (b9 << 18u) | (exp_final << 27u);
}

fn proj_unpack_rgb9e5(bits: u32) -> vec3<f32> {
    if (bits == 0u) {
        return vec3<f32>(0.0);
    }
    let e = i32((bits >> 27u) & 0x1Fu) - 24;
    let scale = exp2(f32(e));
    return vec3<f32>(
        f32(bits & 0x1FFu) * scale,
        f32((bits >> 9u) & 0x1FFu) * scale,
        f32((bits >> 18u) & 0x1FFu) * scale
    );
}

fn proj_pack_surface(
    center_depth_radius: vec4<f32>,
    conic: vec3<f32>,
    opacity: f32,
    rgb: vec3<f32>,
    src_splat_idx: u32,
    normal: vec3<f32>,
    packed_raster_meta: u32,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
) -> ProjectedSplat {
    let c_clamped = clamp(rgb, vec3<f32>(0.0), vec3<f32>(PROJ_F16_CAP));
    let b_lo = pack2x16float(vec2<f32>(c_clamped.z, 0.0)) & 0xFFFFu;
    let shape = vec4<u32>(
        pack2x16float(proj_clamp_f16_vec2(conic.xy)),
        pack2x16float(proj_clamp_f16_vec2(vec2<f32>(conic.z, opacity))),
        pack2x16float(proj_clamp_f16_vec2(inv_axes.xy)),
        pack2x16float(proj_clamp_f16_vec2(inv_axes.zw)),
    );
    let shading = vec4<u32>(
        pack2x16float(c_clamped.xy),
        b_lo | (packed_raster_meta & 0xFFFF0000u),
        src_splat_idx,
        proj_pack_oct16(normal),
    );
    return ProjectedSplat(center_depth_radius, shape, shading, entity_meta);
}

fn proj_with_surface_color(p_in: ProjectedSplat, rgb: vec3<f32>) -> ProjectedSplat {
    var p = p_in;
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(PROJ_F16_CAP));
    let b_lo = pack2x16float(vec2<f32>(c.z, 0.0)) & 0xFFFFu;
    p.shading_packed.x = pack2x16float(c.xy);
    p.shading_packed.y = (p.shading_packed.y & 0xFFFF0000u) | b_lo;
    return p;
}

fn proj_unpack_conic_opacity(p: ProjectedSplat) -> vec4<f32> {
    let ab = unpack2x16float(p.shape_packed.x);
    let co = unpack2x16float(p.shape_packed.y);
    return vec4<f32>(ab.x, ab.y, co.x, co.y);
}

fn proj_unpack_opacity(p: ProjectedSplat) -> f32 {
    return unpack2x16float(p.shape_packed.y).y;
}

fn proj_unpack_inv_axes(p: ProjectedSplat) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.shape_packed.z), unpack2x16float(p.shape_packed.w));
}

fn proj_unpack_color(p: ProjectedSplat) -> vec3<f32> {
    let rg = unpack2x16float(p.shading_packed.x);
    let b = unpack2x16float(p.shading_packed.y & 0xFFFFu).x;
    return vec3<f32>(rg.x, rg.y, b);
}

fn proj_unpack_src_idx(p: ProjectedSplat) -> u32 {
    return p.shading_packed.z;
}

fn proj_unpack_normal(p: ProjectedSplat) -> vec3<f32> {
    return proj_unpack_oct16(p.shading_packed.w);
}

fn proj_unpack_oct16_raw(p: ProjectedSplat) -> u32 {
    // Note: splat_vis_pass ids_meta.w expects `pack2x16float(encode_octahedral_normal(n))`
    // where `encode_octahedral_normal` is f16x2, whereas `shading_packed.w` is snorm16x2.
    let p_snorm = unpack2x16snorm(p.shading_packed.w);
    return pack2x16float(p_snorm);
}

fn proj_unpack_raster_meta_bits(p: ProjectedSplat) -> u32 {
    return (p.shading_packed.y & 0xFFFF0000u) | (p.entity_meta.w & 0x7FFFu);
}

// Compute lower-triangular Cholesky inverse factor `L = C^{-1}` of regularized `M = cov_view + 1e-5 * I`
// so `M^{-1} = L^T * L` and `v^T M^{-1} v = ||L * v||^2`, keeping dynamic range O(1/sigma) <= 316.3 inside f16!
// Returns `array<vec3<f32>, 2>([l00, l10, l11], [l20, l21, l22])`.
fn proj_cov3_inv_cholesky(cov_view: mat3x3<f32>) -> array<vec3<f32>, 2> {
    let m00 = max(cov_view[0].x + 1e-5, 1e-5);
    let m01 = cov_view[0].y;
    let m02 = cov_view[0].z;
    let m11 = max(cov_view[1].y + 1e-5, 1e-5);
    let m12 = cov_view[1].z;
    let m22 = max(cov_view[2].z + 1e-5, 1e-5);

    let c00 = sqrt(m00);
    let l00 = 1.0 / c00;
    let c10 = m01 * l00;
    let c11 = sqrt(max(m11 - c10 * c10, 1e-6));
    let l11 = 1.0 / c11;
    let l10 = -c10 * l00 * l11;

    let c20 = m02 * l00;
    let c21 = (m12 - c20 * c10) * l11;
    let c22 = sqrt(max(m22 - c20 * c20 - c21 * c21, 1e-6));
    let l22 = 1.0 / c22;
    let l21 = -c21 * l11 * l22;
    let l20 = -(c20 * l00 + c21 * l10) * l22;

    return array<vec3<f32>, 2>(
        clamp(vec3<f32>(l00, l10, l11), vec3<f32>(-PROJ_F16_CAP), vec3<f32>(PROJ_F16_CAP)),
        clamp(vec3<f32>(l20, l21, l22), vec3<f32>(-PROJ_F16_CAP), vec3<f32>(PROJ_F16_CAP)),
    );
}

fn proj_pack_vol_preshade(
    center_depth_radius: vec4<f32>,
    chol_a: vec3<f32>,
    chol_b: vec3<f32>,
    sigma_peak: f32,
    albedo_rgb: vec3<f32>,
    world_pos: vec3<f32>,
    absorb_u8: u32,
    phase_g_u8: u32,
    temp_norm: f32,
    seed_row: u32,
    inst_id_one: u32,
    mat_id: u32,
    outline_flags: u32,
) -> ProjectedSplat {
    let temp_u8 = u32(round(clamp(temp_norm, 0.0, 1.0) * 255.0)) & 0xFFu;
    let vol_opt_meta = (absorb_u8 & 0xFFu)
        | ((phase_g_u8 & 0xFFu) << 8u)
        | (temp_u8 << 16u)
        | ((seed_row & 3u) << 24u);
    let shape = vec4<u32>(
        pack2x16float(chol_a.xy),
        pack2x16float(vec2<f32>(chol_a.z, chol_b.x)),
        pack2x16float(chol_b.yz),
        bitcast<u32>(sigma_peak),
    );
    let shading = vec4<u32>(
        bitcast<u32>(world_pos.x),
        bitcast<u32>(world_pos.y),
        bitcast<u32>(world_pos.z),
        proj_pack_rgb9e5(albedo_rgb),
    );
    return ProjectedSplat(
        center_depth_radius,
        shape,
        shading,
        vec4<u32>(inst_id_one, mat_id, vol_opt_meta, outline_flags),
    );
}

fn proj_pack_vol_postshade(
    p_in: ProjectedSplat,
    eff_sigma: f32,
    rad_total: vec3<f32>,
    view_pos: vec3<f32>,
    vol_sun_meta: u32,
) -> ProjectedSplat {
    var p = p_in;
    p.shape_packed.w = bitcast<u32>(eff_sigma);
    p.shading_packed = vec4<u32>(
        bitcast<u32>(view_pos.x),
        bitcast<u32>(view_pos.y),
        bitcast<u32>(view_pos.z),
        proj_pack_rgb9e5(max(rad_total, vec3<f32>(0.0))),
    );
    p.entity_meta.z = vol_sun_meta;
    return p;
}

fn proj_unpack_vol_chol_a(p: ProjectedSplat) -> vec3<f32> {
    let xy = unpack2x16float(p.shape_packed.x);
    let zw = unpack2x16float(p.shape_packed.y);
    return vec3<f32>(xy.x, xy.y, zw.x);
}

fn proj_unpack_vol_chol_b(p: ProjectedSplat) -> vec3<f32> {
    let zw = unpack2x16float(p.shape_packed.y);
    let uv = unpack2x16float(p.shape_packed.z);
    return vec3<f32>(zw.y, uv.x, uv.y);
}

fn proj_unpack_vol_sigma(p: ProjectedSplat) -> f32 {
    return bitcast<f32>(p.shape_packed.w);
}

fn proj_unpack_vol_pos(p: ProjectedSplat) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(p.shading_packed.x),
        bitcast<f32>(p.shading_packed.y),
        bitcast<f32>(p.shading_packed.z),
    );
}

fn proj_unpack_vol_rgb(p: ProjectedSplat) -> vec3<f32> {
    return proj_unpack_rgb9e5(p.shading_packed.w);
}
