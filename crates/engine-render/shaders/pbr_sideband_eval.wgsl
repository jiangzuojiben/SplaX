// P0: Sideband Continuous Per-Splat PBR Evaluation Pass (`@workgroup_size(256, 1, 1)`).
// Patches `projected[idx].entity_meta.z` (`rough_u8 | metal_u8<<8 | ao_u8<<16 | model_ramp_u8<<24`)
// with continuous 8-bit per-splat `(roughness, metallic, ao)` while keeping `project_splats.wgsl`
// strictly at 8/8 WebGPU Core storage buffers and `SplatGpu` strictly 64 bytes!
// Uses ONLY 4/8 storage buffers (5/8 in full-pool mode) and is skipped completely when `pbr_sideband_count == 0`.

struct PbrEvalUniform {
    counts: vec4<u32>, // x = splat_count, y = 0, z = 0, w = 0
};

struct PbrInstanceMetaGpu {
    word_offset: u32,
    splat_count: u32,
    base_splat: u32,
    flags: u32,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct SplatClusterGpu {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    instance_idx: u32,
    first_splat: u32,
    count_opacity_flags: u32,
    lod_error_packed: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pbr_u: PbrEvalUniform;
// Full-pool mode (`cs_pbr_sideband`): bindings 1, 2, 3, 4 (4/8 Storage Buffers).
// Clustered mode (`cs_pbr_sideband_clustered`): bindings 2, 3, 4, 5 (4/8 Storage Buffers).
@group(0) @binding(1) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(2) var<storage, read> pbr_instance_meta: array<PbrInstanceMetaGpu>;
@group(0) @binding(3) var<storage, read> pbr_sideband: array<u32>;
@group(0) @binding(4) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(5) var<storage, read> vis_clusters: array<SplatClusterGpu>;

fn apply_pbr_sideband_for_splat(proj_slot: u32, src_idx: u32, pbr_meta: PbrInstanceMetaGpu) {
    if (proj_slot >= arrayLength(&projected) || projected[proj_slot].center_depth_radius.w <= 0.0) {
        return;
    }
    if (src_idx < pbr_meta.base_splat) {
        return;
    }
    let local_idx = src_idx - pbr_meta.base_splat;
    if (local_idx >= pbr_meta.splat_count) {
        return;
    }
    let word_idx = pbr_meta.word_offset + local_idx;
    if (word_idx >= arrayLength(&pbr_sideband)) {
        return;
    }
    let pbr_word = pbr_sideband[word_idx];
    // Bit 24 = SPLAT_PBR_FLAG_VALID
    if (((pbr_word >> 24u) & 1u) == 0u) {
        return;
    }
    let cur_pbr = projected[proj_slot].entity_meta.z;
    // Preserve high 8 bits (`model_ramp_u8 = shading_model | (ramp_u << 4)`) and replace low 24 bits (rough, metal, ao).
    projected[proj_slot].entity_meta.z = (cur_pbr & 0xFF000000u) | (pbr_word & 0x00FFFFFFu);
}

@compute @workgroup_size(256, 1, 1)
fn cs_pbr_sideband(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= pbr_u.counts.x) {
        return;
    }
    if (projected[idx].center_depth_radius.w <= 0.0) {
        return;
    }
    let inst_idx = splat_instance_ids[idx];
    if (inst_idx >= arrayLength(&pbr_instance_meta)) {
        return;
    }
    let pbr_meta = pbr_instance_meta[inst_idx];
    if ((pbr_meta.flags & 1u) == 0u || pbr_meta.splat_count == 0u) {
        return;
    }
    apply_pbr_sideband_for_splat(idx, idx, pbr_meta);
}

var<workgroup> wg_pbr_cluster: SplatClusterGpu;
var<workgroup> wg_pbr_meta: PbrInstanceMetaGpu;

@compute @workgroup_size(256, 1, 1)
fn cs_pbr_sideband_clustered(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        let c = vis_clusters[wg_id.x];
        wg_pbr_cluster = c;
        if (c.instance_idx < arrayLength(&pbr_instance_meta)) {
            wg_pbr_meta = pbr_instance_meta[c.instance_idx];
        } else {
            wg_pbr_meta = PbrInstanceMetaGpu(0u, 0u, 0u, 0u);
        }
    }
    workgroupBarrier();

    let pbr_meta = wg_pbr_meta;
    if ((pbr_meta.flags & 1u) == 0u || pbr_meta.splat_count == 0u) {
        return;
    }
    let c = wg_pbr_cluster;
    let count = c.count_opacity_flags & 0x1FFu;
    if (lid >= count) {
        return;
    }
    let src_idx = c.first_splat + lid;
    let proj_slot = wg_id.x * 256u + lid;
    if (src_idx >= pbr_u.counts.x) {
        return;
    }
    apply_pbr_sideband_for_splat(proj_slot, src_idx, pbr_meta);
}
