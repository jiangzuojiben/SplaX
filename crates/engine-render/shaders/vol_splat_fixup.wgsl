// 1-thread compute fixup bridging `project_splats` dual-draw indirect args:
// Sets `vol.first_instance = opaque.instance_count` so `vol_splat_raster` / `vol_splat_shade`
// reads strictly `[opaque_count .. opaque_count + vol_count)` from `sort_vals` after a single Radix Sort!

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct DualDrawIndirectArgs {
    opaque: DrawIndirectArgs,
    vol: DrawIndirectArgs,
};

@group(0) @binding(0) var<storage, read_write> draw_indirect: DualDrawIndirectArgs;

@compute @workgroup_size(1)
fn cs_vol_splat_fixup() {
    draw_indirect.vol.first_instance = draw_indirect.opaque.instance_count;
}
