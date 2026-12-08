// Full-sphere octahedral mapping [0, 1]^2 <-> unit vec3<f32> for World-Space 3D Radiance Cascades.
// Reuses `oct_sign_not_zero` from `common/pbr_brdf.wgsl`.

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-6);
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return p * 0.5 + vec2<f32>(0.5);
}

fn oct_decode(uv01: vec2<f32>) -> vec3<f32> {
    let f = clamp(uv01, vec2<f32>(0.0), vec2<f32>(1.0)) * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) {
        let folded = (1.0 - abs(n.yx)) * oct_sign_not_zero(n.xy);
        n = vec3<f32>(folded.x, folded.y, n.z);
    }
    return normalize(n);
}

fn oct_cell_center_dir(cell: vec2<u32>, probe_dim: u32) -> vec3<f32> {
    let uv = (vec2<f32>(cell) + vec2<f32>(0.5)) / max(f32(probe_dim), 1.0);
    return oct_decode(uv);
}

fn oct_dir_to_uv(dir: vec3<f32>) -> vec2<f32> {
    return oct_encode(dir);
}
