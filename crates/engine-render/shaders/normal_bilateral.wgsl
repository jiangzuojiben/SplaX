// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`, `encode_octahedral_normal`).
// O(W*H) Screen-Space 5x5 Joint-Bilateral Normal Filter replacing the O(N) object-space EWA accum pass.
// Preserves sharp >=60 deg creases, rejects cross-instance & depth discontinuities, and passes through
// sky / crisp-custom-normal splat pixels untouched.

@group(0) @binding(0) var gbuf_raw_normal: texture_2d<f32>;
@group(0) @binding(1) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(2) var gbuf_instance: texture_2d<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec2<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_depth, 0));
    let px = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));

    let raw_oct = textureLoad(gbuf_raw_normal, px, 0).xy;
    let raw_d = textureLoad(gbuf_depth, px, 0).r;
    let inst_p = textureLoad(gbuf_instance, px, 0).r;

    // Sky, empty background, or crisp custom-normal splat instance (bit 30 / 31 set) -> exact passthrough.
    if (raw_d >= 900.0 || inst_p == 0u || (inst_p & 0xC0000000u) != 0u) {
        return raw_oct;
    }

    let n_p = decode_octahedral_normal(raw_oct);
    let sigma_d = clamp(raw_d * 0.015, 0.03, 0.45);
    let inv_sigma_d = 1.0 / sigma_d;

    var acc_n = n_p;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let qy = px.y + dy;
        if (qy < 0 || qy >= dims.y) {
            continue;
        }
        let dy2 = f32(dy * dy);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let qx = px.x + dx;
            if (qx < 0 || qx >= dims.x) {
                continue;
            }
            let q = vec2<i32>(qx, qy);

            // Strictly isolate per-instance geometry (zero cross-entity normal bleeding).
            let inst_q = textureLoad(gbuf_instance, q, 0).r;
            if (inst_q != inst_p) {
                continue;
            }

            let d_q = textureLoad(gbuf_depth, q, 0).r;
            let dz = (d_q - raw_d) * inv_sigma_d;
            if (abs(dz) > 2.5) {
                continue;
            }

            let n_q = decode_octahedral_normal(textureLoad(gbuf_raw_normal, q, 0).xy);
            let n_dot = dot(n_p, n_q);
            let w_norm = smoothstep(0.50, 0.82, n_dot);
            if (w_norm <= 1e-4) {
                continue;
            }

            let r2 = f32(dx * dx) + dy2;
            let w_spatial = exp(-0.5 * r2 / 1.8225); // sigma = 1.35 px
            let w_depth = exp(-dz * dz);
            let w = w_spatial * w_depth * w_norm;
            acc_n = acc_n + n_q * w;
        }
    }

    if (dot(acc_n, acc_n) > 1e-8) {
        return encode_octahedral_normal(normalize(acc_n));
    }
    return raw_oct;
}
