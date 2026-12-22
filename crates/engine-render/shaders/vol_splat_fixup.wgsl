// 1-thread compute fixup bridging `project_splats` multi-draw indirect args:
// - Sets `vol.first_instance = opaque.instance_count` so unified translucent shade/raster passes
//   read strictly `[opaque_count .. opaque_count + unified_translucent_count)` from `sort_vals`
//   after a single Radix Sort!
// - Sets `shade_dispatch = [ceil(vol.instance_count / 256), 1, 1, 0]` for indirect compute pre-shading.

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct DualDrawIndirectArgs {
    opaque: DrawIndirectArgs,
    vol: DrawIndirectArgs,
    opaque_earlyz: DrawIndirectArgs,
    opaque_earlyz_p2: DrawIndirectArgs,
    cluster_state: vec4<u32>,
    shade_dispatch: vec4<u32>,
};

@group(0) @binding(0) var<storage, read_write> draw_indirect: DualDrawIndirectArgs;

@compute @workgroup_size(1)
fn cs_vol_splat_fixup() {
    let trans_n = draw_indirect.vol.instance_count;
    draw_indirect.vol.first_instance = draw_indirect.opaque.instance_count;
    let wg_x = (trans_n + 255u) / 256u;
    draw_indirect.shade_dispatch = vec4<u32>(wg_x, 1u, 1u, 0u);
}
