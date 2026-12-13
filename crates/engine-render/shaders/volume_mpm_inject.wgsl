// Phase 5 MLS-MPM Particle -> DynamicVolumePool 3D Density Injection Shader
// Zero-copy reads `GpuSplatPool::active_splats_buf` (`SplatGpu`, 64 bytes each)
// and splats particles into any active `MpmInject` (`mode == 2`) 32^3 slot using fixed-point `atomicAdd`!

struct SplatGpu {
    pos_opacity: vec4<f32>,
    cov_a: vec4<f32>,
    cov_b: vec4<f32>,
    color_kind: vec4<u32>,
};

struct FluidSimSlotGpu {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    slot_meta: vec4<u32>, // x = slot_idx, y = mode (2 = MpmInject), z = splat_count, w = step_counter
};

@group(0) @binding(0) var<storage, read> sim_slots: array<FluidSimSlotGpu>;
@group(0) @binding(1) var<storage, read> active_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read_write> mpm_accum: array<atomic<u32>>;
@group(0) @binding(3) var scalar_in: texture_3d<f32>;
@group(0) @binding(4) var scalar_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(64, 1, 1)
fn cs_mpm_vol_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < 131072u) {
        atomicStore(&mpm_accum[idx], 0u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_mpm_vol_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sp_idx = gid.x;
    let total_splats = arrayLength(&active_splats);
    if (sp_idx >= total_splats) {
        return;
    }
    let sp = active_splats[sp_idx];
    if (sp.pos_opacity.w <= 0.01) {
        return;
    }
    let wpos = sp.pos_opacity.xyz;

    for (var s = 0u; s < 4u; s = s + 1u) {
        let sl = sim_slots[s];
        if (sl.slot_meta.y != 2u || sp_idx >= sl.slot_meta.z) {
            continue;
        }
        let lp = (sl.world_to_local * vec4<f32>(wpos, 1.0)).xyz;
        if (any(abs(lp) > vec3<f32>(0.48))) {
            continue;
        }
        let uvw = clamp(lp + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(0.999));
        // 2x2x2 trilinear splat kernel (8 atomics/splat vs 27 = 3.4x less global atomic contention!)
        let fcoord = clamp(uvw * 32.0 - vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(30.999));
        let base = vec3<u32>(floor(fcoord));
        let frac = clamp(fcoord - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
        let weight_total = clamp(sl.params_b.w * sp.pos_opacity.w * 768.0, 8.0, 6144.0);
        let slot_z_base = s * 32u;

        for (var dz = 0u; dz < 2u; dz = dz + 1u) {
            let wz = select(1.0 - frac.z, frac.z, dz != 0u);
            let z_off = (slot_z_base + base.z + dz) * 1024u;
            for (var dy = 0u; dy < 2u; dy = dy + 1u) {
                let wyz = wz * select(1.0 - frac.y, frac.y, dy != 0u);
                let yz_off = z_off + (base.y + dy) * 32u;
                for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                    let w_f = wyz * select(1.0 - frac.x, frac.x, dx != 0u) * weight_total;
                    let w = u32(w_f);
                    if (w > 0u) {
                        atomicAdd(&mpm_accum[yz_off + base.x + dx], w);
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(4, 4, 4)
fn cs_mpm_vol_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let slot_idx = gid.z >> 5u;
    let sl = sim_slots[slot_idx];
    let p = vec3<i32>(gid);
    let prev = textureLoad(scalar_in, p, 0);
    if (sl.slot_meta.y != 2u) {
        textureStore(scalar_out, p, prev);
        return;
    }
    let flat = (gid.z * 32u + gid.y) * 32u + gid.x;
    let raw = atomicLoad(&mpm_accum[flat]);
    let injected = clamp(f32(raw) / 1024.0, 0.0, 2.5);
    let decayed = prev.x * 0.88;
    let out_d = max(decayed, injected);
    textureStore(scalar_out, p, vec4<f32>(out_d, prev.y * 0.9, 0.0, 0.0));
}
