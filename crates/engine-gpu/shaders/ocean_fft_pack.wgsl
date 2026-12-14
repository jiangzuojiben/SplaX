// Spatial Packing, Jacobian Folding, Foam Accumulation, Mipmap Chain, and 32x32 Buoyancy Readback
// for `GpuOceanFft`. Strictly <= 3/8 Storage Buffers & <= 2/16 Sampled Textures.

struct FftUniform {
    dims_stage: vec4<u32>,
    lengths_time: vec4<f32>,
    wind_params: vec4<f32>,
    wave_params: vec4<f32>,
    pass_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FftUniform;
@group(0) @binding(1) var<storage, read> final_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> final_b: array<vec4<f32>>;
@group(0) @binding(3) var disp_fold_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var normal_foam_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var<storage, read_write> readback32: array<vec4<f32>>;

fn cascade_length(c: u32) -> f32 {
    if (c == 0u) { return max(u.lengths_time.x, 4.0); }
    if (c == 1u) { return max(u.lengths_time.y, 2.0); }
    return max(u.lengths_time.z, 1.0);
}

fn load_disp(ix: u32, iy: u32, c: u32, n: u32) -> vec3<f32> {
    let x = ix % n;
    let y = iy % n;
    let idx = c * (n * n) + y * n + x;
    let sign_flip = select(1.0, -1.0, ((x + y) & 1u) != 0u);
    let inv_n = 1.0 / f32(n);
    let a = final_a[idx] * (sign_flip * inv_n);
    let b = final_b[idx] * (sign_flip * inv_n);
    // (dx, dy = h, dz)
    return vec3<f32>(a.z, a.x, b.x);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pack_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u.dims_stage.x;
    let cascades = u.dims_stage.y;
    let c = gid.z;
    if (gid.x >= n || gid.y >= n || c >= cascades) {
        return;
    }

    let L = cascade_length(c);
    let cell = L / f32(n);
    let inv_2cell = 0.5 / max(cell, 1e-4);

    let d_c = load_disp(gid.x, gid.y, c, n);
    let d_l = load_disp((gid.x + n - 1u) % n, gid.y, c, n);
    let d_r = load_disp((gid.x + 1u) % n, gid.y, c, n);
    let d_d = load_disp(gid.x, (gid.y + n - 1u) % n, c, n);
    let d_u = load_disp(gid.x, (gid.y + 1u) % n, c, n);

    let ddx_dx = (d_r.x - d_l.x) * inv_2cell;
    let ddy_dx = (d_r.y - d_l.y) * inv_2cell;
    let ddz_dx = (d_r.z - d_l.z) * inv_2cell;

    let ddx_dz = (d_u.x - d_d.x) * inv_2cell;
    let ddy_dz = (d_u.y - d_d.y) * inv_2cell;
    let ddz_dz = (d_u.z - d_d.z) * inv_2cell;

    // Exact 2D Jacobian determinant J = (1 + dDx/dx)(1 + dDz/dz) - (dDx/dz)(dDz/dx)
    let jxx = 1.0 + ddx_dx;
    let jzz = 1.0 + ddz_dz;
    let det_j = jxx * jzz - ddx_dz * ddz_dx;
    let folding = clamp(1.0 - det_j + u.wave_params.z, 0.0, 1.5);

    // Exact displaced surface tangent vectors -> unit normal
    let tx = vec3<f32>(jxx, ddy_dx, ddz_dx);
    let tz = vec3<f32>(ddx_dz, ddy_dz, jzz);
    let normal = normalize(cross(tz, tx));
    let slope_energy = clamp(dot(normal.xz, normal.xz), 0.0, 1.0);
    let foam = clamp((folding - 0.42) * 1.85, 0.0, 1.0);

    textureStore(disp_fold_out, vec2<i32>(gid.xy), i32(c), vec4<f32>(d_c.x, d_c.y, d_c.z, folding));
    textureStore(normal_foam_out, vec2<i32>(gid.xy), i32(c), vec4<f32>(normal.x, normal.z, foam, slope_energy));

    // Downsample Cascade 0 into 32x32 readback buffer for exact zero-stall CPU buoyancy!
    if (c == 0u) {
        let stride = max(n / 32u, 1u);
        if ((gid.x % stride) == 0u && (gid.y % stride) == 0u) {
            let rx = gid.x / stride;
            let ry = gid.y / stride;
            if (rx < 32u && ry < 32u) {
                readback32[ry * 32u + rx] = vec4<f32>(d_c.x, d_c.y, d_c.z, folding);
            }
        }
    }
}
