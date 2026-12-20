// End-of-deformation-stage Play-mode incremental PersistentPaint compute pass (2/8 SB).
// Updates ONLY target color bits (`cov0_color.w` bits 0..24, preserving `ramp_id` bits 24..32)
// and optional material-slot bits (`cov1_kind.w` bits 19..24 and 26..32, preserving kind/footprint/seed)
// on `live_splats` AFTER rest->live copy, skinning, terrain trails, chemistry, foliage, and semantic motion.

struct PlayPaintUniform {
    patch_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct PlayPaintPatchGpu {
    splat_idx: u32,
    rgb24: u32,
    /// Bit 31 = has_mat_slot; bits 0..11 = 11-bit local_mat_slot
    mat_slot_encoded: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: PlayPaintUniform;
@group(0) @binding(1) var<storage, read> patches: array<PlayPaintPatchGpu>;
@group(0) @binding(2) var<storage, read_write> live_splats: array<SplatGpu>;

@compute @workgroup_size(64)
fn cs_apply_play_paint(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.patch_count || i >= arrayLength(&patches)) {
        return;
    }
    let op = patches[i];
    let dst_idx = op.splat_idx;
    if (dst_idx >= arrayLength(&live_splats)) {
        return;
    }
    var s = live_splats[dst_idx];
    let old_color_bits = bitcast<u32>(s.cov0_color.w);
    let new_color_bits = (old_color_bits & 0xFF000000u) | (op.rgb24 & 0x00FFFFFFu);
    s.cov0_color.w = bitcast<f32>(new_color_bits);

    if ((op.mat_slot_encoded & 0x80000000u) != 0u) {
        let mat_slot = op.mat_slot_encoded & 0x7FFu;
        let lo5 = (mat_slot & 0x1Fu) << 19u;
        let hi6 = ((mat_slot >> 5u) & 0x3Fu) << 26u;
        let old_kind_bits = bitcast<u32>(s.cov1_kind.w);
        // Preserve kind_id (0..16), footprint (16..19), and seed_row (24..26); replace only mat_slot bits!
        let new_kind_bits = (old_kind_bits & 0x0307FFFFu) | lo5 | hi6;
        s.cov1_kind.w = bitcast<f32>(new_kind_bits);
    }

    live_splats[dst_idx] = s;
}
