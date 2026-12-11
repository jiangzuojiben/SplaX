// AMD FidelityFX Super Resolution 1.0-Style Spatial EASU (Edge-Adaptive Spatial Upsampling).
// Operates in invertible Reinhard-compressed HDR space and outputs full-res Rgba16Float.

struct UpscalerUniform {
    dims: vec4<f32>,      // xy = render_w, render_h; zw = target_w, target_h
    params: vec4<f32>,    // x = taa_blend, y = variance_gamma, z = reactive_weight, w = rcas_sharpness
    jitter_uv: vec4<f32>, // unused here
    flags: vec4<u32>,     // flags
    sky_reproj: mat4x4<f32>,
    cam_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> up_u: UpscalerUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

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

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

fn hdr_compress(c: vec3<f32>) -> vec3<f32> {
    let p = max(c, vec3<f32>(0.0));
    return p / (1.0 + max3(p));
}

fn hdr_decompress(c: vec3<f32>) -> vec3<f32> {
    let p = clamp(c, vec3<f32>(0.0), vec3<f32>(0.9995));
    return p / max(1.0 - max3(p), 1e-4);
}

fn load_comp(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let cp = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    return hdr_compress(textureLoad(scene_hdr, cp, 0).rgb);
}

fn easu_tap(
    off: vec2<f32>,
    dir: vec2<f32>,
    len_sq: vec2<f32>,
    lob: f32,
    clp: f32
) -> f32 {
    let rot = vec2<f32>(
        off.x * dir.x + off.y * dir.y,
        off.x * (-dir.y) + off.y * dir.x
    );
    // AMD FSR 1.0 EASU `len_sq` scales squared ellipse radii (not linear radii, which caused 4th-power overshoot).
    let d2 = min(rot.x * rot.x * len_sq.x + rot.y * rot.y * len_sq.y, clp);
    var w_b = (2.0 / 5.0) * d2 - 1.0;
    var w_a = lob * d2 - 1.0;
    w_b = w_b * w_b * (25.0 / 16.0) - (25.0 / 16.0 - 1.0);
    w_a = w_a * w_a;
    return w_b * w_a;
}

fn dir_grad(
    c: vec3<f32>,
    l: vec3<f32>,
    r: vec3<f32>,
    t: vec3<f32>,
    b: vec3<f32>,
    dir_acc: ptr<function, vec2<f32>>,
    len_acc: ptr<function, f32>,
    w_quad: f32
) {
    let lc = luma_rec709(c);
    let ll = luma_rec709(l);
    let lr = luma_rec709(r);
    let lt = luma_rec709(t);
    let lb = luma_rec709(b);

    let dc_x = lr - ll;
    let z_x = max(abs(lr - lc), abs(lc - ll));
    let len_x = clamp(abs(dc_x) / max(z_x, 1e-4), 0.0, 1.0);

    let dc_y = lb - lt;
    let z_y = max(abs(lb - lc), abs(lc - lt));
    let len_y = clamp(abs(dc_y) / max(z_y, 1e-4), 0.0, 1.0);

    *dir_acc = *dir_acc + vec2<f32>(dc_x, dc_y) * w_quad;
    *len_acc = *len_acc + (len_x * len_x + len_y * len_y) * 0.5 * w_quad;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let idims = vec2<i32>(textureDimensions(scene_hdr, 0));
    let fdims = vec2<f32>(idims);

    let pp = in.uv * fdims - vec2<f32>(0.5);
    let fp = floor(pp);
    let f = pp - fp;
    let ip = vec2<i32>(fp);

    // 12-tap EASU neighborhood around bilinear quad (f, g, j, k):
    //     b  c
    //  e  f  g  h
    //  i  j  k  l
    //     n  o
    let b = load_comp(ip + vec2<i32>( 0, -1), idims);
    let c = load_comp(ip + vec2<i32>( 1, -1), idims);
    let e = load_comp(ip + vec2<i32>(-1,  0), idims);
    let fc = load_comp(ip + vec2<i32>( 0,  0), idims);
    let g = load_comp(ip + vec2<i32>( 1,  0), idims);
    let h = load_comp(ip + vec2<i32>( 2,  0), idims);
    let i_s = load_comp(ip + vec2<i32>(-1,  1), idims);
    let j = load_comp(ip + vec2<i32>( 0,  1), idims);
    let k = load_comp(ip + vec2<i32>( 1,  1), idims);
    let l = load_comp(ip + vec2<i32>( 2,  1), idims);
    let n = load_comp(ip + vec2<i32>( 0,  2), idims);
    let o = load_comp(ip + vec2<i32>( 1,  2), idims);

    var dir = vec2<f32>(0.0);
    var edge_len = 0.0;
    dir_grad(fc, e, g, b, j, &dir, &edge_len, (1.0 - f.x) * (1.0 - f.y));
    dir_grad(g, fc, h, c, k, &dir, &edge_len, f.x * (1.0 - f.y));
    dir_grad(j, i_s, k, fc, n, &dir, &edge_len, (1.0 - f.x) * f.y);
    dir_grad(k, j, l, g, o, &dir, &edge_len, f.x * f.y);

    let dir_sq = dot(dir, dir);
    let safe_dir = select(vec2<f32>(1.0, 0.0), dir * inverseSqrt(max(dir_sq, 1e-8)), dir_sq > 1e-6);
    let aniso = clamp(edge_len, 0.0, 1.0);
    let stretch = (1.0 / max(abs(safe_dir.x), abs(safe_dir.y)));
    let len_sq = vec2<f32>(
        1.0 + (stretch - 1.0) * aniso,
        1.0 - 0.5 * aniso
    );
    let lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * aniso;
    let clp = 1.0 / max(lob, 1e-3);

    var w_sum = 0.0;
    var c_sum = vec3<f32>(0.0);
    let taps_c = array<vec3<f32>, 12>(b, c, e, fc, g, h, i_s, j, k, l, n, o);
    let taps_p = array<vec2<f32>, 12>(
        vec2<f32>( 0.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0,  0.0), vec2<f32>(0.0,  0.0), vec2<f32>(1.0, 0.0), vec2<f32>(2.0, 0.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>(0.0,  1.0), vec2<f32>(1.0, 1.0), vec2<f32>(2.0, 1.0),
        vec2<f32>( 0.0,  2.0), vec2<f32>(1.0,  2.0)
    );
    for (var t = 0; t < 12; t = t + 1) {
        let wt = easu_tap(taps_p[t] - f, safe_dir, len_sq, lob, clp);
        w_sum = w_sum + wt;
        c_sum = c_sum + taps_c[t] * wt;
    }

    let min4 = min(min(fc, g), min(j, k));
    let max4 = max(max(fc, g), max(j, k));
    let clamped_comp = clamp(c_sum / max(w_sum, 1e-4), min4, max4);
    let out_alpha = textureSampleLevel(scene_hdr, linear_sampler, in.uv, 0.0).a;
    return vec4<f32>(hdr_decompress(clamped_comp), out_alpha);
}
