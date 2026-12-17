// 3DGS-Native Screen-Space Glyph / ASCII Stylization Pass
// Consumes upstream 3DGS HDR radiance (`scene_hdr`) + G-Buffer depth & world normals
// (+ optional custom `DynamicTexturePool` glyph atlas) and outputs stylized HDR cells into `stylized_virtual`.

struct GlyphAsciiUniform {
    dims_cell: vec4<f32>,      // x = virtual_w, y = virtual_h, z = cell_size_px, w = depth_edge_weight
    fg_tint_boost: vec4<f32>,  // xyz = fg_tint, w = fg_boost
    bg_color_mix: vec4<f32>,   // xyz = bg_color, w = bg_mix
    atlas_params: vec4<f32>,   // x = jitter_stability, y = has_custom_atlas, z = atlas_cols, w = atlas_rows
    flags: vec4<u32>,          // x = charset_mode, y = color_mode, z = cell_size_px, w = reserved
};

@group(0) @binding(0) var<uniform> u: GlyphAsciiUniform;
@group(0) @binding(1) var scene_hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var gbuf_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal_tex: texture_2d<f32>;
@group(0) @binding(4) var custom_atlas_tex: texture_2d<f32>;
@group(0) @binding(5) var atlas_sampler: sampler;
@group(0) @binding(6) var<storage, read> exposure_state: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let u0 = f32((vid << 1u) & 2u);
    let v0 = f32(vid & 2u);
    out.uv = vec2<f32>(u0, v0);
    out.pos = vec4<f32>(u0 * 2.0 - 1.0, 1.0 - v0 * 2.0, 0.0, 1.0);
    return out;
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Samples a compact 5x7 procedural bitmap font encoded into two u32 values (rows 0..3 & rows 4..6).
fn eval_5x7_bitmap(lo: u32, hi: u32, gx: i32, gy: i32) -> f32 {
    if (gx < 0 || gx >= 5 || gy < 0 || gy >= 7) {
        return 0.0;
    }
    let row_bits = select((hi >> u32((gy - 4) * 5)) & 31u, (lo >> u32(gy * 5)) & 31u, gy < 4);
    let bit = (row_bits >> u32(4 - gx)) & 1u;
    return select(0.0, 1.0, bit != 0u);
}

fn sample_ascii_5x7(rank: i32, gx: i32, gy: i32) -> f32 {
    // 10 density ramp characters: ' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'
    var lo = 0u;
    var hi = 0u;
    if (rank <= 0) {
        return 0.0;
    } else if (rank == 1) {
        // '.'
        hi = 0x2000u; // row 6 dot
    } else if (rank == 2) {
        // ':'
        lo = 0x042000u;
        hi = 0x2000u;
    } else if (rank == 3) {
        // '-'
        lo = 0x70000u;
    } else if (rank == 4) {
        // '='
        lo = 0x70E00u;
        hi = 0x001Cu;
    } else if (rank == 5) {
        // '+'
        lo = 0x7C210u;
        hi = 0x0004u;
    } else if (rank == 6) {
        // '*'
        lo = 0x547D4u;
        hi = 0x0015u;
    } else if (rank == 7) {
        // '#'
        lo = 0xF57D5u;
        hi = 0x2B5Fu;
    } else if (rank == 8) {
        // '%'
        lo = 0x18548u;
        hi = 0x3194u;
    } else {
        // '@'
        lo = 0x8C78Eu;
        hi = 0x3A3Eu;
    }
    return eval_5x7_bitmap(lo, hi, gx, gy);
}

fn sample_botanical_5x7(rank: i32, gx: i32, gy: i32) -> f32 {
    // 0: empty, 1: seed dot, 2: sprout '/', 3: stem '|', 4: twin leaf 'Y', 5: petal '+', 6: frond, 7: blossom, 8+: dense canopy
    var lo = 0u;
    var hi = 0u;
    if (rank <= 0) {
        return 0.0;
    } else if (rank == 1) {
        hi = 0x0040u;
    } else if (rank == 2) {
        // '/' diagonal shoot
        lo = 0x11104u;
        hi = 0x2104u;
    } else if (rank == 3) {
        // vertical reed/stem
        lo = 0x21084u;
        hi = 0x2108u;
    } else if (rank == 4) {
        // Y sprout
        lo = 0x22891u;
        hi = 0x0842u;
    } else if (rank == 5) {
        // leaf bud
        lo = 0x7249Cu;
        hi = 0x0844u;
    } else if (rank == 6) {
        // triple frond
        lo = 0xF54F5u;
        hi = 0x0884u;
    } else if (rank == 7) {
        // blossom star
        lo = 0xF75F5u;
        hi = 0x2A55u;
    } else {
        // full canopy tuft
        lo = 0xFF7DFu;
        hi = 0x3BDEu;
    }
    return eval_5x7_bitmap(lo, hi, gx, gy);
}

// Compact 3x3 glyph inside a 4x4 cell (leaving column 3 and row 3 as a 1px gutter) for 4px-5px cells.
fn sample_compact_3x3(rank: i32, mx: i32, my: i32, botanical: bool) -> f32 {
    if (rank <= 0 || mx < 0 || mx >= 3 || my < 0 || my >= 3) {
        return 0.0;
    }
    var hit = false;
    if (rank == 1) {
        hit = (mx == 1) && (my == 2);
    } else if (rank == 2) {
        hit = (mx == 1) && (my == 0 || my == 2);
    } else if (rank == 3) {
        hit = select(my == 1, (mx + my) == 2, botanical);
    } else if (rank == 4) {
        hit = ((mx == 1) && (my == 0 || my == 2)) || ((my == 1) && (mx == 0 || mx == 2));
    } else if (rank == 5) {
        hit = (mx == 1) || (my == 1);
    } else if (rank == 6) {
        hit = (my == 0) || (my == 2);
    } else if (rank == 7) {
        hit = (mx == 0) || (mx == 2) || (mx == 1 && my == 1);
    } else if (rank == 8) {
        hit = !(mx == 1 && my == 1);
    } else {
        hit = true;
    }
    return select(0.0, 1.0, hit);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vw = i32(max(u.dims_cell.x, 1.0));
    let vh = i32(max(u.dims_cell.y, 1.0));
    let dims = vec2<i32>(vw, vh);
    let cell_sz = max(u.dims_cell.z, 4.0);

    let px = floor(in.pos.xy);
    let cell_id = floor(px / cell_sz);
    let local_uv = fract(px / cell_sz);

    let center_f = cell_id * cell_sz + vec2<f32>(cell_sz * 0.5);
    let tl_f = cell_id * cell_sz + vec2<f32>(cell_sz * 0.25);
    let br_f = cell_id * cell_sz + vec2<f32>(cell_sz * 0.75);

    let c_center = clamp(vec2<i32>(center_f), vec2<i32>(0), dims - vec2<i32>(1));
    let c_tl = clamp(vec2<i32>(tl_f), vec2<i32>(0), dims - vec2<i32>(1));
    let c_br = clamp(vec2<i32>(br_f), vec2<i32>(0), dims - vec2<i32>(1));

    let hdr_c = textureLoad(scene_hdr_tex, c_center, 0).rgb;
    let hdr_tl = textureLoad(scene_hdr_tex, c_tl, 0).rgb;
    let hdr_br = textureLoad(scene_hdr_tex, c_br, 0).rgb;
    let stab = clamp(u.atlas_params.x, 0.0, 1.0);
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let cell_hdr = mix(hdr_c, (hdr_c * 2.0 + hdr_tl + hdr_br) * 0.25, stab) * exp_mult;

    let ddims = vec2<i32>(textureDimensions(gbuf_depth_tex, 0));
    let scale_gbuf = vec2<f32>(ddims) / vec2<f32>(dims);
    let g_center = clamp(vec2<i32>(center_f * scale_gbuf), vec2<i32>(0), ddims - vec2<i32>(1));
    let g_step_px = max(vec2<i32>(round(vec2<f32>(f32(cell_sz)) * scale_gbuf)), vec2<i32>(1));
    let d_c = textureLoad(gbuf_depth_tex, g_center, 0).r;
    let d_r = textureLoad(gbuf_depth_tex, clamp(g_center + vec2<i32>(g_step_px.x, 0), vec2<i32>(0), ddims - vec2<i32>(1)), 0).r;
    let d_d = textureLoad(gbuf_depth_tex, clamp(g_center + vec2<i32>(0, g_step_px.y), vec2<i32>(0), ddims - vec2<i32>(1)), 0).r;
    let n_c = textureLoad(gbuf_normal_tex, g_center, 0).xyz;
    let n_r = textureLoad(gbuf_normal_tex, clamp(g_center + vec2<i32>(g_step_px.x, 0), vec2<i32>(0), ddims - vec2<i32>(1)), 0).xyz;

    let fg_present = select(0.0, 1.0, d_c > 1e-4 && d_c < 50000.0);
    let depth_diff = (abs(d_c - d_r) + abs(d_c - d_d)) / max(d_c + 0.25, 0.25);
    let norm_diff = length(n_c - n_r) * 0.5;
    let edge_boost = clamp((depth_diff * 1.4 + norm_diff * 0.5) * u.dims_cell.w * fg_present, 0.0, 0.65);

    let base_luma = luma_rec709(cell_hdr);
    let tone_val = clamp(log2(1.0 + base_luma * u.fg_tint_boost.w * 2.2) / 2.2 + edge_boost * 0.35, 0.0, 1.0);
    let rank = clamp(i32(round(tone_val * 9.0)), 0, 9);

    var ink_mask = 0.0;
    let charset = u.flags.x;
    if (charset == 3u && u.atlas_params.y > 0.5) {
        let cols = max(u.atlas_params.z, 1.0);
        let rows = max(u.atlas_params.w, 1.0);
        let total = max(cols * rows, 1.0);
        let idx = floor(tone_val * max(total - 1.0, 0.0));
        let col = idx % cols;
        let row = floor(idx / cols);
        let atlas_uv = (vec2<f32>(col, row) + clamp(local_uv, vec2<f32>(0.02), vec2<f32>(0.98))) / vec2<f32>(cols, rows);
        let samp = textureSampleLevel(custom_atlas_tex, atlas_sampler, atlas_uv, 0.0);
        ink_mask = max(samp.r, samp.a * luma_rec709(samp.rgb));
    } else if (charset == 1u) {
        // Block / Stipple shading based on Bayer sub-cell pattern
        let sx = i32(floor(local_uv.x * 4.0));
        let sy = i32(floor(local_uv.y * 4.0));
        let thresh = f32(((sx * 3 + sy * 5) % 9) + 1) / 10.0;
        ink_mask = select(0.0, 1.0, tone_val >= thresh && (sx < 3 || tone_val > 0.65));
    } else if (cell_sz < 6.0) {
        let mx = clamp(i32(floor(local_uv.x * 4.0)), 0, 3);
        let my = clamp(i32(floor(local_uv.y * 4.0)), 0, 3);
        ink_mask = sample_compact_3x3(rank, mx, my, charset == 2u);
    } else {
        // Map cell local UV to crisp 5x7 glyph texels inside an 8x8 cell margin
        let gx = i32(floor(local_uv.x * 6.0)) - 0;
        let gy = i32(floor(local_uv.y * 8.0));
        if (charset == 2u) {
            ink_mask = sample_botanical_5x7(rank, gx, gy);
        } else {
            ink_mask = sample_ascii_5x7(rank, gx, gy);
        }
    }

    let bg_fill = mix(u.bg_color_mix.xyz, cell_hdr * 0.45, u.bg_color_mix.w);
    var fg_hdr: vec3<f32>;
    let color_mode = u.flags.y;
    if (color_mode == 1u) {
        fg_hdr = u.fg_tint_boost.xyz * max(base_luma * u.fg_tint_boost.w, 0.25 * fg_present + edge_boost);
    } else if (color_mode == 2u) {
        fg_hdr = u.fg_tint_boost.xyz * (0.8 + edge_boost);
    } else {
        // Quantized 3DGS HDR Scene Color preserving physical shading + emissives without tinting scene hue
        fg_hdr = cell_hdr * (1.0 + edge_boost * 0.6) * u.fg_tint_boost.w;
    }

    let out_hdr = mix(bg_fill, fg_hdr, clamp(ink_mask, 0.0, 1.0));
    return vec4<f32>(out_hdr, 1.0);
}
