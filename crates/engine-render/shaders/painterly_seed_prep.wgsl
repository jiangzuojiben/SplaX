// Painterly Pass 2.5A: Prepare indirect compute dispatch & 3-layer `DrawIndirectArgs` + clear tile hashes.
// Bindings (`painterly_seed_prep_bgl`): 4 storage buffers (WebGPU Core compliant, zero indirect-usage conflict).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct PainterlyUniform {
    brush_a: vec4<f32>,
    brush_b: vec4<f32>,
    brush_c: vec4<f32>,
    flow_a: vec4<f32>,
    flow_b: vec4<f32>,
    impasto_a: vec4<f32>,
    impasto_b: vec4<f32>,
    ink_a: vec4<f32>,
    ink_b: vec4<f32>,
    frame_col: vec4<f32>,
    history_a: vec4<f32>,
    relief_point: vec4<f32>,
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>,
    anime_a: vec4<f32>,
    anime_b: vec4<f32>,
    seed_tiles: vec4<u32>,
};

struct DrawIndirectArgsRead {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct DualDrawIndirectArgsRead {
    opaque: DrawIndirectArgsRead,
    vol: DrawIndirectArgsRead,
    opaque_earlyz: DrawIndirectArgsRead,
    opaque_earlyz_p2: DrawIndirectArgsRead,
    cluster_state: vec4<u32>,
};

struct DrawIndirectArgsPlain {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

// 128-byte buffer holding 3-layer DrawIndirectArgs (at byte offsets 0, 16, 32) + tile/count metadata.
struct StrokeDrawBuffer {
    draw_l0: DrawIndirectArgsPlain, // byte offset 0  (Layer 0: Broad block-in)
    draw_l1: DrawIndirectArgsPlain, // byte offset 16 (Layer 1: Mid structure)
    draw_l2: DrawIndirectArgsPlain, // byte offset 32 (Layer 2: Fine detail & highlights)
    counts: vec4<u32>,              // [n_earlyz, n_sorted, total_tiles, 0]
    caps: vec4<u32>,                // [cap_l0, cap_l1, cap_l2, max_strokes]
    grid_l01: vec4<u32>,            // [cols0, rows0, cols1, rows1]
    grid_l2: vec4<u32>,             // [cols2, rows2, tile_off1, tile_off2]
    tiles: vec4<u32>,               // [tile_l0, tile_l1, tile_l2, 0]
};

struct DispatchIndirectBuffer {
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var<storage, read> draw_indirect_in: DualDrawIndirectArgsRead;
@group(0) @binding(3) var<storage, read_write> tile_min_hash: array<u32>;
@group(0) @binding(4) var<storage, read_write> stroke_draw: StrokeDrawBuffer;
@group(0) @binding(5) var<storage, read_write> stroke_dispatch: DispatchIndirectBuffer;

@compute @workgroup_size(1)
fn cs_prep_seed() {
    let vw = max(u32(round(cam.viewport_focal.x)), 1u);
    let vh = max(u32(round(cam.viewport_focal.y)), 1u);

    let tile_l0 = max(paint_u.seed_tiles.x, 4u);
    let tile_l1 = max(paint_u.seed_tiles.y, 4u);
    let tile_l2 = max(paint_u.seed_tiles.z, 4u);

    let cols0 = (vw + tile_l0 - 1u) / tile_l0;
    let rows0 = (vh + tile_l0 - 1u) / tile_l0;
    let cols1 = (vw + tile_l1 - 1u) / tile_l1;
    let rows1 = (vh + tile_l1 - 1u) / tile_l1;
    let cols2 = (vw + tile_l2 - 1u) / tile_l2;
    let rows2 = (vh + tile_l2 - 1u) / tile_l2;

    let cap0 = cols0 * rows0;
    let cap1 = cols1 * rows1;
    let cap2 = cols2 * rows2;
    let total_tiles = min(cap0 + cap1 + cap2, arrayLength(&tile_min_hash));

    let cpu_ov = paint_u.frame_col.w;
    var n_earlyz = 0u;
    var n_sorted = 0u;
    if (cpu_ov >= 0.0) {
        n_earlyz = 0u;
        n_sorted = u32(round(cpu_ov));
    } else {
        n_earlyz = draw_indirect_in.opaque_earlyz.instance_count;
        n_sorted = draw_indirect_in.opaque.instance_count;
    }
    let total_vis = n_earlyz + n_sorted;
    let wg_x = (total_vis + 255u) / 256u;

    stroke_dispatch.wg_x = wg_x;
    stroke_dispatch.wg_y = 1u;
    stroke_dispatch.wg_z = 1u;
    stroke_dispatch.pad = 0u;

    stroke_draw.draw_l0 = DrawIndirectArgsPlain(6u, 0u, 0u, 0u);
    stroke_draw.draw_l1 = DrawIndirectArgsPlain(6u, 0u, 0u, cap0);
    stroke_draw.draw_l2 = DrawIndirectArgsPlain(6u, 0u, 0u, cap0 + cap1);

    stroke_draw.counts = vec4<u32>(n_earlyz, n_sorted, total_tiles, 0u);
    stroke_draw.caps = vec4<u32>(cap0, cap1, cap2, cap0 + cap1 + cap2);
    stroke_draw.grid_l01 = vec4<u32>(cols0, rows0, cols1, rows1);
    stroke_draw.grid_l2 = vec4<u32>(cols2, rows2, cap0, cap0 + cap1);
    stroke_draw.tiles = vec4<u32>(tile_l0, tile_l1, tile_l2, 0u);
}

@compute @workgroup_size(256)
fn cs_clear_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total_tiles = stroke_draw.counts.z;
    if (idx < total_tiles && idx < arrayLength(&tile_min_hash)) {
        tile_min_hash[idx] = 0xFFFFFFFFu;
    }
}
