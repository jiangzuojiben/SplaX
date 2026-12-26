use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_splat::types::{GpuInstance, MaterialGpu, SplatGpu};
use glam::{Mat4, Vec4};

pub const RADIX_BLOCK_SIZE: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SortPassUniform {
    shift: u32,
    max_elements: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SortMeta {
    num_elements: u32,
    num_blocks: u32,
    hist_len: u32,
    num_chunks: u32,
    src_block_base: u32,
    src_block_count: u32,
    dst_val_base: u32,
    compact_l2: u32,
}

const COMPACT_SPINE_WGSL: &str = r#"
struct PrepUniform {
    max_elements: u32,
    total_blocks: u32,
    num_l2: u32,
    use_dynamic_l2: u32,
};
struct SortMeta {
    num_elements: u32,
    num_blocks: u32,
    hist_len: u32,
    num_chunks: u32,
    src_block_base: u32,
    src_block_count: u32,
    dst_val_base: u32,
    compact_l2: u32,
};
@group(0) @binding(0) var<uniform> cfg: PrepUniform;
@group(0) @binding(1) var<storage, read_write> l2_sums: array<u32>;
@group(0) @binding(2) var<storage, read_write> sort_meta: SortMeta;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<u32>;

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_compact_l2: u32;

@compute @workgroup_size(256)
fn cs_compact_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    // All lanes must take the same number of iterations around the barriers.
    // A direct read from read_write storage is non-uniform in WGSL.
    var num_l2 = cfg.num_l2;
    if (cfg.use_dynamic_l2 != 0u) {
        if (lid == 0u) {
            wg_compact_l2 = sort_meta.compact_l2;
        }
        num_l2 = workgroupUniformLoad(&wg_compact_l2);
    }
    let num_iters = (num_l2 + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_scan[lid] = 0u;
        if (idx < num_l2) {
            wg_scan[lid] = l2_sums[idx];
        }
        workgroupBarrier();

        var offset = 1u;
        for (var d = 128u; d > 0u; d = d >> 1u) {
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
            }
            offset = offset << 1u;
            workgroupBarrier();
        }
        let iter_total = wg_scan[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_scan[255] = 0u;
        }
        workgroupBarrier();
        for (var d = 1u; d < 256u; d = d << 1u) {
            offset = offset >> 1u;
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let t = wg_scan[ai];
                wg_scan[ai] = wg_scan[bi];
                wg_scan[bi] = wg_scan[bi] + t;
            }
            workgroupBarrier();
        }
        if (idx < num_l2) {
            l2_sums[idx] = wg_scan[lid] + running;
        }
        running = running + iter_total;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let vis_n = min(running, cfg.max_elements);
        let num_blocks = (vis_n + 255u) / 256u;
        let hist_len = 256u * num_blocks;
        let num_chunks = (hist_len + 255u) / 256u;
        let num_l2_hist = (num_chunks + 255u) / 256u;

        sort_meta.num_elements = vis_n;
        sort_meta.num_blocks = num_blocks;
        sort_meta.hist_len = hist_len;
        sort_meta.num_chunks = num_chunks;

        // Offset 0: blocks dispatch (cs_histogram, cs_scatter, cs_compact_copy_back)
        indirect_args[0] = num_blocks;
        indirect_args[1] = 1u;
        indirect_args[2] = 1u;
        indirect_args[3] = 0u;
        // Offset 16: chunks dispatch (cs_scan_blocks, cs_add_spine)
        indirect_args[4] = num_chunks;
        indirect_args[5] = 1u;
        indirect_args[6] = 1u;
        indirect_args[7] = 0u;
        // Offset 32: l2 chunks dispatch (cs_scan_l2, cs_add_l2)
        indirect_args[8] = num_l2_hist;
        indirect_args[9] = 1u;
        indirect_args[10] = 1u;
        indirect_args[11] = 0u;
        // Offset 48: l2 spine dispatch (1 when vis_n > 0 else 0)
        indirect_args[12] = select(0u, 1u, num_l2_hist > 0u);
        indirect_args[13] = 1u;
        indirect_args[14] = 1u;
        indirect_args[15] = 0u;
    }
}
"#;

const COMPACT_RANGE_PREP_WGSL: &str = r#"
struct RangeCfg {
    mode: u32, // 0 = P1 opaque, 1 = P2 opaque, 2 = Combined P1+P2 sortable
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
struct CullMetaDispatch {
    p1_dispatch: vec4<u32>,
    p2_dispatch: vec4<u32>,
    total_dispatch: vec4<u32>,
    counts: vec4<u32>, // [p1_clusters, p2_clusters, total_clusters, _pad]
};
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
    cluster_state: vec4<u32>, // [p1_clusters, p2_clusters, p1_opaque_count, phase]
};
struct SortMeta {
    num_elements: u32,
    num_blocks: u32,
    hist_len: u32,
    num_chunks: u32,
    src_block_base: u32,
    src_block_count: u32,
    dst_val_base: u32,
    compact_l2: u32,
};
@group(0) @binding(0) var<uniform> rcfg: RangeCfg;
@group(0) @binding(1) var<storage, read> cull_meta: CullMetaDispatch;
@group(0) @binding(2) var<storage, read> draw_indirect: DualDrawIndirectArgs;
@group(0) @binding(3) var<storage, read_write> sort_meta: SortMeta;
@group(0) @binding(4) var<storage, read_write> compact_indirect: array<u32>;

@compute @workgroup_size(1)
fn cs_compact_range_prep() {
    var src_base = 0u;
    var src_count = 0u;
    var dst_base = 0u;
    if (rcfg.mode == 0u) {
        src_base = 0u;
        src_count = cull_meta.counts.x;
        dst_base = 0u;
    } else if (rcfg.mode == 1u) {
        src_base = cull_meta.counts.x;
        src_count = cull_meta.counts.y;
        dst_base = draw_indirect.cluster_state.z;
    } else {
        src_base = 0u;
        src_count = cull_meta.counts.z;
        dst_base = 0u;
    }
    let l2 = (src_count + 255u) / 256u;
    sort_meta.src_block_base = src_base;
    sort_meta.src_block_count = src_count;
    sort_meta.dst_val_base = dst_base;
    sort_meta.compact_l2 = l2;

    // Offset 0: blocks dispatch [src_count, 1, 1, 0]
    compact_indirect[0] = src_count;
    compact_indirect[1] = 1u;
    compact_indirect[2] = 1u;
    compact_indirect[3] = 0u;
    // Offset 16: l2 dispatch [l2, 1, 1, 0]
    compact_indirect[4] = l2;
    compact_indirect[5] = 1u;
    compact_indirect[6] = 1u;
    compact_indirect[7] = 0u;
}
"#;

/// Encode positive linear camera depth into a 31-bit back-to-front sortable key matching
/// `project_splats.wgsl::encode_back_to_front_depth_key` bit-for-bit (exact IEEE-754 f32 order).
#[inline]
pub fn encode_back_to_front_depth_key_31(depth: f32) -> u32 {
    let depth_bits = depth.max(1e-6).to_bits();
    (!depth_bits & 0x7FFF_FFFF).min(0x7FFF_FFFD)
}

/// Stable O(N) 3-pass LSD radix sort for 31-bit keys (`11 + 11 + 9` bits, 8KB L1-resident histogram).
fn radix_sort_31bit_pairs(pairs: &mut Vec<(u32, u32)>, scratch: &mut Vec<(u32, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    scratch.resize(n, (0, 0));

    // Pass 0: bits 0..11 (2048 buckets) -> pairs into scratch
    let mut counts = [0u32; 2048];
    for &(k, _) in pairs.iter() {
        counts[(k & 0x7FF) as usize] += 1;
    }
    let mut sum = 0u32;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &(k, idx) in pairs.iter() {
        let b = (k & 0x7FF) as usize;
        let dst = counts[b] as usize;
        scratch[dst] = (k, idx);
        counts[b] += 1;
    }

    // Pass 1: bits 11..22 (2048 buckets) -> scratch into pairs
    counts.fill(0);
    for &(k, _) in scratch.iter() {
        counts[((k >> 11) & 0x7FF) as usize] += 1;
    }
    sum = 0;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &(k, idx) in scratch.iter() {
        let b = ((k >> 11) & 0x7FF) as usize;
        let dst = counts[b] as usize;
        pairs[dst] = (k, idx);
        counts[b] += 1;
    }

    // Pass 2: bits 22..31 (512 buckets) -> pairs into scratch, then swap back
    let mut hi_counts = [0u32; 512];
    for &(k, _) in pairs.iter() {
        hi_counts[((k >> 22) & 0x1FF) as usize] += 1;
    }
    sum = 0;
    for c in hi_counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    for &(k, idx) in pairs.iter() {
        let b = ((k >> 22) & 0x1FF) as usize;
        let dst = hi_counts[b] as usize;
        scratch[dst] = (k, idx);
        hi_counts[b] += 1;
    }

    std::mem::swap(pairs, scratch);
}

/// Fast O(N) stable 31-bit float-exact CPU Radix Sort (back-to-front), respecting GPU instance
/// transforms, Active flags, and Track A/B partitioning (matches GPU 32-bit Radix Sort bit-for-bit):
/// - `[0 .. opaque_count)`: visible opaque surface splats sorted back-to-front
/// - `[opaque_count .. opaque_count + vol_count)`: visible `VolumetricMedia` splats sorted back-to-front
/// Returns `(opaque_count, vol_count)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_counting_sort_back_to_front(
    splats: &[SplatGpu],
    instances: &[GpuInstance],
    materials: &[MaterialGpu],
    splat_instance_ids: &[u32],
    camera: &OrbitCamera,
    virt_w: u32,
    virt_h: u32,
    out_indices: &mut Vec<u32>,
) -> (u32, u32) {
    let u = camera.build_uniform(virt_w, virt_h, 0.0);
    let view = Mat4::from_cols_array_2d(&u.view);
    let near = camera.near;
    let far = camera.far;

    let is_ortho = u.params[0] > 0.5;
    let mut keys_op: Vec<(u32, u32)> = Vec::with_capacity(splats.len());
    let mut keys_trans: Vec<(u32, u32)> = Vec::new();

    for (idx, s) in splats.iter().enumerate() {
        let mut world_p = Vec4::new(s.pos_density[0], s.pos_density[1], s.pos_density[2], 1.0);
        let mut is_vol = s.is_volumetric_media();
        let mut inst_flags = 0u32;
        let mut mat_id = 0u32;
        let mut opacity = s.pos_density[3];
        if let Some(&inst_idx) = splat_instance_ids.get(idx) {
            if inst_idx == u32::MAX {
                continue;
            }
            if let Some(inst) = instances.get(inst_idx as usize) {
                if !inst.is_active() {
                    continue;
                }
                inst_flags = inst.entity_id_flags[2];
                mat_id = inst.material_id();
                if (inst_flags & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT) != 0 {
                    let meta_bits = s.cov1_kind[3].to_bits();
                    let local_slot =
                        ((meta_bits >> 19) & 0x1F) | (((meta_bits >> 26) & 0x3F) << 5);
                    mat_id = mat_id.wrapping_add(local_slot);
                }
                if inst.is_volumetric_media() {
                    is_vol = true;
                }
                if !inst.is_world_space_live() {
                    let m = Mat4::from_cols_array_2d(&inst.model);
                    world_p = m * world_p;
                }
                if (inst_flags & engine_splat::types::INSTANCE_FLAG_MAT_OVERRIDE) != 0 {
                    opacity = (opacity * inst.tint_material[3]).clamp(0.0, 1.0);
                }
            }
        }
        let mat = materials.get(mat_id as usize);
        if let Some(m) = mat {
            if m.is_volumetric_media() {
                is_vol = true;
            }
            let override_meta = ((m.packed_ext[2] >> 16) & engine_splat::types::MAT_EXT_OVERRIDE_META) != 0;
            if (inst_flags & engine_splat::types::INSTANCE_FLAG_MAT_OVERRIDE) == 0 && override_meta {
                opacity = m.base_color_opacity[3].clamp(0.0, 1.0);
            }
        }
        if opacity <= 0.001 {
            continue;
        }
        let is_unified_translucent = if is_vol {
            true
        } else {
            let inst_ov = ((inst_flags & engine_splat::types::INSTANCE_FLAG_ALPHA_OVERRIDE_MASK)
                >> engine_splat::types::INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT) as u8;
            let resolved_mode = match inst_ov {
                engine_splat::types::INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER => {
                    engine_splat::types::ALPHA_MODE_BAYER_DITHER
                }
                engine_splat::types::INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT => {
                    engine_splat::types::ALPHA_MODE_TRANSLUCENT
                }
                engine_splat::types::INSTANCE_ALPHA_OVERRIDE_OPAQUE => {
                    engine_splat::types::ALPHA_MODE_OPAQUE
                }
                _ => {
                    let mat_mode = mat.map_or(engine_splat::types::ALPHA_MODE_AUTO, |m| m.alpha_mode());
                    if mat_mode != engine_splat::types::ALPHA_MODE_AUTO {
                        mat_mode
                    } else {
                        let pixel_ov = mat.is_some_and(|m| {
                            ((m.packed_ext[0] >> 30) & engine_splat::types::MAT_FLAG_PIXEL_OVERRIDE) != 0
                        });
                        if pixel_ov {
                            engine_splat::types::ALPHA_MODE_BAYER_DITHER
                        } else if opacity < 0.90 {
                            engine_splat::types::ALPHA_MODE_TRANSLUCENT
                        } else {
                            engine_splat::types::ALPHA_MODE_OPAQUE
                        }
                    }
                }
            };
            resolved_mode == engine_splat::types::ALPHA_MODE_TRANSLUCENT
        };

        let p = view * world_p;
        let depth = -p.z;
        if !(depth > near && depth < far) {
            continue;
        }
        let metric = if is_ortho {
            depth
        } else {
            p.truncate().length()
        };
        let key = encode_back_to_front_depth_key_31(metric);
        if is_unified_translucent {
            keys_trans.push((key, idx as u32));
        } else {
            keys_op.push((key, idx as u32));
        }
    }

    let mut scratch: Vec<(u32, u32)> = Vec::new();
    radix_sort_31bit_pairs(&mut keys_op, &mut scratch);
    radix_sort_31bit_pairs(&mut keys_trans, &mut scratch);

    let op_count = keys_op.len();
    let trans_count = keys_trans.len();
    out_indices.clear();
    out_indices.reserve(op_count + trans_count);
    out_indices.extend(keys_op.iter().map(|&(_, idx)| idx));
    out_indices.extend(keys_trans.iter().map(|&(_, idx)| idx));

    (op_count as u32, trans_count as u32)
}

/// Full-GPU 4-pass 8-bit LSD Radix Sort (32-bit exact float depth keys + partition bit, 256 buckets, 100% stable).
/// Supports visibility-compacted indirect dispatch, two-level parallel prefix scan, and coalesced local-sort scatter.
pub struct GpuRadixSorter {
    bgl: wgpu::BindGroupLayout,
    prep_bgl: wgpu::BindGroupLayout,
    range_prep_bgl: wgpu::BindGroupLayout,
    compact_spine_pipeline: wgpu::ComputePipeline,
    range_prep_pipeline: wgpu::ComputePipeline,
    compact_count_pipeline: wgpu::ComputePipeline,
    compact_scan_l2_pipeline: wgpu::ComputePipeline,
    compact_add_l2_pipeline: wgpu::ComputePipeline,
    compact_scatter_pipeline: wgpu::ComputePipeline,
    compact_copy_back_pipeline: wgpu::ComputePipeline,
    histogram_pipeline: wgpu::ComputePipeline,
    scan_blocks_pipeline: wgpu::ComputePipeline,
    scan_l2_pipeline: wgpu::ComputePipeline,
    scan_l2_spine_pipeline: wgpu::ComputePipeline,
    add_l2_pipeline: wgpu::ComputePipeline,
    add_spine_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    scatter_vals_only_pipeline: wgpu::ComputePipeline,
    params_pass_bufs: [wgpu::Buffer; 4],
    params_opaque_compact_buf: wgpu::Buffer,
    params_opaque_implicit_buf: wgpu::Buffer,
    params_direct_sortable_2pass_buf: wgpu::Buffer,
    params_cluster_opaque_buf: wgpu::Buffer,
    params_cluster_sortable_buf: wgpu::Buffer,
    prep_uniform_buf: wgpu::Buffer,
    prep_cluster_uniform_buf: wgpu::Buffer,
    range_mode_bufs: [wgpu::Buffer; 3],
    sort_meta_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    compact_indirect_buf: wgpu::Buffer,
    keys_b_buf: wgpu::Buffer,
    vals_b_buf: wgpu::Buffer,
    opaque_vals_buf: wgpu::Buffer,
    opaque_vals_gen: u64,
    block_hist_buf: wgpu::Buffer,
    block_sums_buf: wgpu::Buffer,
    l2_sums_buf: wgpu::Buffer,
    bg_passes: Option<[wgpu::BindGroup; 4]>,
    bg_2pass_0: Option<wgpu::BindGroup>,
    bg_2pass_1: Option<wgpu::BindGroup>,
    bg_opaque_compact: Option<wgpu::BindGroup>,
    bg_opaque_implicit: Option<wgpu::BindGroup>,
    bg_direct_sortable_2pass: Option<wgpu::BindGroup>,
    bg_cluster_opaque: Option<wgpu::BindGroup>,
    bg_cluster_sortable: Option<wgpu::BindGroup>,
    prep_bg: Option<wgpu::BindGroup>,
    prep_cluster_bg: Option<wgpu::BindGroup>,
    range_prep_bgs: [Option<wgpu::BindGroup>; 3],
    bound_keys_a: Option<wgpu::Buffer>,
    bound_vals_a: Option<wgpu::Buffer>,
    bound_cull_meta: Option<wgpu::Buffer>,
    bound_draw_indirect: Option<wgpu::Buffer>,
    last_uniform_padded_n: u32,
    capacity_padded: u32,
}

impl GpuRadixSorter {
    pub fn padded_count(n: usize) -> u32 {
        let n = n.max(1) as u32;
        n.div_ceil(RADIX_BLOCK_SIZE) * RADIX_BLOCK_SIZE
    }

    pub fn opaque_vals_buf(&self) -> &wgpu::Buffer {
        &self.opaque_vals_buf
    }

    pub fn opaque_vals_generation(&self) -> u64 {
        self.opaque_vals_gen
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix_sort_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/radix_sort.wgsl").into()),
        });
        let prep_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix_sort_compact_spine_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPACT_SPINE_WGSL.into()),
        });
        let range_prep_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix_sort_compact_range_prep_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPACT_RANGE_PREP_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radix_sort_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, true),
            ],
        });

        let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radix_sort_prep_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radix_sort_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let prep_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radix_sort_prep_layout"),
            bind_group_layouts: &[&prep_bgl],
            push_constant_ranges: &[],
        });
        let range_prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radix_sort_range_prep_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let range_prep_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radix_sort_range_prep_layout"),
            bind_group_layouts: &[&range_prep_bgl],
            push_constant_ranges: &[],
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let compact_spine_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_compact_spine"),
            layout: Some(&prep_layout),
            module: &prep_shader,
            entry_point: Some("cs_compact_spine"),
            compilation_options: Default::default(),
            cache: None,
        });
        let range_prep_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_compact_range_prep"),
            layout: Some(&range_prep_layout),
            module: &range_prep_shader,
            entry_point: Some("cs_compact_range_prep"),
            compilation_options: Default::default(),
            cache: None,
        });
        let compact_count_pipeline = make_pipe("cs_compact_count");
        let compact_scan_l2_pipeline = make_pipe("cs_compact_scan_l2");
        let compact_add_l2_pipeline = make_pipe("cs_compact_add_l2");
        let compact_scatter_pipeline = make_pipe("cs_compact_scatter");
        let compact_copy_back_pipeline = make_pipe("cs_compact_copy_back");
        let histogram_pipeline = make_pipe("cs_histogram");
        let scan_blocks_pipeline = make_pipe("cs_scan_blocks");
        let scan_l2_pipeline = make_pipe("cs_scan_l2");
        let scan_l2_spine_pipeline = make_pipe("cs_scan_l2_spine");
        let add_l2_pipeline = make_pipe("cs_add_l2");
        let add_spine_pipeline = make_pipe("cs_add_spine");
        let scatter_pipeline = make_pipe("cs_scatter");
        let scatter_vals_only_pipeline = make_pipe("cs_scatter_vals_only");

        let make_uniform = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<SortPassUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let make_scratch = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        let sort_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_meta"),
            size: std::mem::size_of::<SortMeta>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_indirect_args"),
            size: 64, // 4 x DispatchIndirectArgs (16B-aligned slots)
            usage: wgpu::BufferUsages::STORAGE
                | engine_gpu::context::INDIRECT_USAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compact_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_sort_compact_indirect"),
            size: 32, // 2 x DispatchIndirectArgs (blocks @ 0, l2 @ 16)
            usage: wgpu::BufferUsages::STORAGE
                | engine_gpu::context::INDIRECT_USAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let range_mode_bufs = std::array::from_fn(|m| {
            let init = [m as u32, 0u32, 0u32, 0u32];
            wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("radix_range_mode_{m}")),
                    contents: bytemuck::cast_slice(&init),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            )
        });

        Self {
            bgl,
            prep_bgl,
            range_prep_bgl,
            compact_spine_pipeline,
            range_prep_pipeline,
            compact_count_pipeline,
            compact_scan_l2_pipeline,
            compact_add_l2_pipeline,
            compact_scatter_pipeline,
            compact_copy_back_pipeline,
            histogram_pipeline,
            scan_blocks_pipeline,
            scan_l2_pipeline,
            scan_l2_spine_pipeline,
            add_l2_pipeline,
            add_spine_pipeline,
            scatter_pipeline,
            scatter_vals_only_pipeline,
            params_pass_bufs: [
                make_uniform("radix_params_0"),
                make_uniform("radix_params_1"),
                make_uniform("radix_params_2"),
                make_uniform("radix_params_3"),
            ],
            params_opaque_compact_buf: make_uniform("radix_params_opaque_compact"),
            params_opaque_implicit_buf: make_uniform("radix_params_opaque_implicit"),
            params_direct_sortable_2pass_buf: make_uniform("radix_params_direct_sortable_2pass"),
            params_cluster_opaque_buf: make_uniform("radix_params_cluster_opaque"),
            params_cluster_sortable_buf: make_uniform("radix_params_cluster_sortable"),
            prep_uniform_buf: make_uniform("radix_prep_uniform"),
            prep_cluster_uniform_buf: make_uniform("radix_prep_cluster_uniform"),
            range_mode_bufs,
            sort_meta_buf,
            indirect_args_buf,
            compact_indirect_buf,
            keys_b_buf: make_scratch("radix_keys_b", 1024),
            vals_b_buf: make_scratch("radix_vals_b", 1024),
            opaque_vals_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix_opaque_vals"),
                size: 1024,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            opaque_vals_gen: 1,
            block_hist_buf: make_scratch("radix_block_hist", 256 * 4),
            block_sums_buf: make_scratch("radix_block_sums", 256),
            l2_sums_buf: make_scratch("radix_l2_sums", 256),
            bg_passes: None,
            bg_2pass_0: None,
            bg_2pass_1: None,
            bg_opaque_compact: None,
            bg_opaque_implicit: None,
            bg_direct_sortable_2pass: None,
            bg_cluster_opaque: None,
            bg_cluster_sortable: None,
            prep_bg: None,
            prep_cluster_bg: None,
            range_prep_bgs: [None, None, None],
            bound_keys_a: None,
            bound_vals_a: None,
            bound_cull_meta: None,
            bound_draw_indirect: None,
            last_uniform_padded_n: 0,
            capacity_padded: 0,
        }
    }

    /// Pre-allocate radix sorter GPU scratch buffers up to `min_padded` elements so incremental
    /// SPXG v2 streaming never triggers mid-stream GPU buffer reallocations or bind-group rebuilds.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, min_padded: u32) -> bool {
        let actual_padded = min_padded.max(RADIX_BLOCK_SIZE);
        if actual_padded <= self.capacity_padded {
            return false;
        }
        let max_by_binding =
            ((device.limits().max_storage_buffer_binding_size / 4) as u32 / RADIX_BLOCK_SIZE)
                * RADIX_BLOCK_SIZE;
        let new_cap = actual_padded
            .checked_next_power_of_two()
            .unwrap_or(actual_padded)
            .max(RADIX_BLOCK_SIZE)
            .min(max_by_binding.max(actual_padded));
        let cap_blocks = (new_cap / RADIX_BLOCK_SIZE).max(1);
        let cap_hist_len = 256 * cap_blocks;
        let cap_chunks = cap_hist_len.div_ceil(RADIX_BLOCK_SIZE);
        let cap_l2 = cap_chunks.div_ceil(RADIX_BLOCK_SIZE).max(1);

        let elem_bytes = (new_cap as u64) * 4;
        let hist_bytes = (cap_hist_len as u64) * 4;
        let sums_bytes = (cap_chunks.max(1) as u64) * 4;
        let l2_bytes = (cap_l2 as u64) * 4;

        self.keys_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_keys_b"),
            size: elem_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // Allocate full `vals_b_buf` capacity so both 4-pass 32-bit KV sort (`encode_sort`) and
        // 2-pass full-16-bit KV sort (`encode_sort_clustered` / `encode_sort_fast_2pass`) preserve
        // exact 32-bit IDs and uniform 16-bit depth precision across any splat count > 65,536!
        self.vals_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_vals_b"),
            size: elem_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.opaque_vals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_opaque_vals"),
            size: elem_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.opaque_vals_gen = self.opaque_vals_gen.wrapping_add(1).max(1);
        self.block_hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_block_hist"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.block_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_block_sums"),
            size: sums_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.l2_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_l2_sums"),
            size: l2_bytes.max(256),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.capacity_padded = new_cap;
        self.prep_bg = None;
        self.prep_cluster_bg = None;
        self.bg_passes = None;
        self.bg_2pass_0 = None;
        self.bg_2pass_1 = None;
        self.bg_opaque_compact = None;
        self.bg_opaque_implicit = None;
        self.bg_direct_sortable_2pass = None;
        self.bg_cluster_opaque = None;
        self.bg_cluster_sortable = None;
        self.last_uniform_padded_n = 0;
        true
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys_a: &wgpu::Buffer,
        vals_a: &wgpu::Buffer,
        padded_n: u32,
        draw_indirect: Option<&wgpu::Buffer>,
    ) {
        let actual_padded = padded_n.max(RADIX_BLOCK_SIZE);
        let num_blocks = (actual_padded / RADIX_BLOCK_SIZE).max(1);
        let hist_len = 256 * num_blocks;
        let num_chunks = hist_len.div_ceil(RADIX_BLOCK_SIZE);
        let num_l2 = num_chunks.div_ceil(RADIX_BLOCK_SIZE).max(1);

        let reallocated = self.ensure_capacity(device, actual_padded);

        const SHIFTS: [u32; 4] = [0, 8, 16, 24];
        const BG_LABELS: [&str; 4] = [
            "radix_bg_pass0",
            "radix_bg_pass1",
            "radix_bg_pass2",
            "radix_bg_pass3",
        ];

        let compact_l2 = num_blocks.div_ceil(RADIX_BLOCK_SIZE).max(1);
        if padded_n != self.last_uniform_padded_n || reallocated {
            for (i, &shift) in SHIFTS.iter().enumerate() {
                let p = SortPassUniform {
                    shift,
                    max_elements: padded_n,
                    _pad0: 0,
                    _pad1: 0,
                };
                queue.write_buffer(&self.params_pass_bufs[i], 0, bytemuck::bytes_of(&p));
            }
            let op_compact_p = SortPassUniform {
                shift: 0,
                max_elements: padded_n,
                _pad0: 1, // mode = 1u: compact Opaque-EarlyZ (key == 0xFFFFFFFEu)
                _pad1: 0,
            };
            queue.write_buffer(
                &self.params_opaque_compact_buf,
                0,
                bytemuck::bytes_of(&op_compact_p),
            );
            let op_imp_p = SortPassUniform {
                shift: 0,
                max_elements: padded_n,
                _pad0: 1 | 4, // mode = 5u: opaque_only | implicit_gid
                _pad1: 0,
            };
            queue.write_buffer(
                &self.params_opaque_implicit_buf,
                0,
                bytemuck::bytes_of(&op_imp_p),
            );
            let dir_sort_2p = SortPassUniform {
                shift: 0,
                max_elements: padded_n,
                _pad0: 4 | 8, // mode = 12u: sortable | implicit_gid | pack_2pass
                _pad1: 0,
            };
            queue.write_buffer(
                &self.params_direct_sortable_2pass_buf,
                0,
                bytemuck::bytes_of(&dir_sort_2p),
            );
            let cl_op_p = SortPassUniform {
                shift: 0,
                max_elements: padded_n,
                _pad0: 1 | 2 | 4, // mode = 7u: opaque_only | indirect_range | implicit_gid
                _pad1: 0,
            };
            queue.write_buffer(
                &self.params_cluster_opaque_buf,
                0,
                bytemuck::bytes_of(&cl_op_p),
            );
            let cl_sort_p = SortPassUniform {
                shift: 0,
                max_elements: padded_n,
                _pad0: 2 | 4 | 8, // mode = 14u: sortable | indirect_range | implicit_gid | pack_2pass
                _pad1: 0,
            };
            queue.write_buffer(
                &self.params_cluster_sortable_buf,
                0,
                bytemuck::bytes_of(&cl_sort_p),
            );

            let prep_u = SortPassUniform {
                shift: padded_n,
                max_elements: num_blocks,
                _pad0: compact_l2,
                _pad1: 0,
            };
            queue.write_buffer(&self.prep_uniform_buf, 0, bytemuck::bytes_of(&prep_u));
            let prep_cl_u = SortPassUniform {
                shift: padded_n,
                max_elements: num_blocks,
                _pad0: compact_l2,
                _pad1: 1, // use_dynamic_l2 = 1u
            };
            queue.write_buffer(&self.prep_cluster_uniform_buf, 0, bytemuck::bytes_of(&prep_cl_u));

            // Seed `sort_meta_buf` & `indirect_args_buf` ONLY on capacity/count changes (zero per-frame host write!)
            let meta = SortMeta {
                num_elements: padded_n,
                num_blocks,
                hist_len,
                num_chunks,
                src_block_base: 0,
                src_block_count: num_blocks,
                dst_val_base: 0,
                compact_l2,
            };
            queue.write_buffer(&self.sort_meta_buf, 0, bytemuck::bytes_of(&meta));
            let ind_words: [u32; 16] = [
                num_blocks, 1, 1, 0,
                num_chunks, 1, 1, 0,
                num_l2, 1, 1, 0,
                1, 1, 1, 0,
            ];
            queue.write_buffer(&self.indirect_args_buf, 0, bytemuck::cast_slice(&ind_words));
            self.last_uniform_padded_n = padded_n;
        }

        let _ = draw_indirect;
        if reallocated || self.prep_bg.is_none() {
            self.prep_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_compact_spine_bg"),
                layout: &self.prep_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.prep_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.l2_sums_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.sort_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.indirect_args_buf.as_entire_binding(),
                    },
                ],
            }));
            self.prep_cluster_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_compact_cluster_spine_bg"),
                layout: &self.prep_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.prep_cluster_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.l2_sums_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.sort_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.indirect_args_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        let bufs_changed = self.bound_keys_a.as_ref() != Some(keys_a)
            || self.bound_vals_a.as_ref() != Some(vals_a);
        if reallocated || bufs_changed || self.bg_passes.is_none() {
            // Ping-pong: pass 0 (A->B), pass 1 (B->A), pass 2 (A->B), pass 3 (B->A) -> final output in A!
            let bgs = std::array::from_fn(|i| {
                let (k_in, v_in, k_out, v_out) = if i % 2 == 0 {
                    (keys_a, vals_a, &self.keys_b_buf, &self.vals_b_buf)
                } else {
                    (&self.keys_b_buf, &self.vals_b_buf, keys_a, vals_a)
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(BG_LABELS[i]),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.params_pass_bufs[i].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: k_in.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: v_in.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: k_out.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: v_out.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                    ],
                })
            });
            self.bg_opaque_compact = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_opaque_compact"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_opaque_compact_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.opaque_vals_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            self.bg_cluster_opaque = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_cluster_opaque"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_cluster_opaque_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.opaque_vals_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            // Compact sortable (implicit_gid = true, vals_in unread):
            // reads `keys_a`, writes 16-bit radial depth -> `keys_b` and full 32-bit `gid` -> `vals_a`.
            self.bg_cluster_sortable = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_cluster_sortable"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_cluster_sortable_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.vals_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            self.bg_opaque_implicit = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_opaque_implicit"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_opaque_implicit_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.opaque_vals_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            self.bg_direct_sortable_2pass = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_direct_sortable_2pass"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_direct_sortable_2pass_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.vals_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            // 2-Pass Full-16-bit Key-Value LSD Sort BindGroups (uniform 16-bit radial depth for ANY vis_n, zero copy_back!):
            //   Pass 0 (shift = 0): `(keys_b, vals_a)` -> `(keys_a, vals_b)`
            //   Pass 1 (shift = 8): `(keys_a, vals_b)` -> `vals_a` (`cs_scatter_vals_only` skips unused `keys_b` write!)
            self.bg_2pass_0 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_2pass_0"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_pass_bufs[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.vals_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            self.bg_2pass_1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_bg_2pass_1"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_pass_bufs[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.vals_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vals_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.sort_meta_buf.as_entire_binding() },
                ],
            }));
            self.bg_passes = Some(bgs);
            self.bound_keys_a = Some(keys_a.clone());
            self.bound_vals_a = Some(vals_a.clone());
        }
    }

    /// Bind cluster culling metadata & draw_indirect buffers for indirect P1/P2/Total compaction.
    pub fn prepare_clustered_range(
        &mut self,
        device: &wgpu::Device,
        cull_meta_buf: &wgpu::Buffer,
        draw_indirect_buf: &wgpu::Buffer,
    ) {
        if self.bound_cull_meta.as_ref() == Some(cull_meta_buf)
            && self.bound_draw_indirect.as_ref() == Some(draw_indirect_buf)
            && self.range_prep_bgs[0].is_some()
        {
            return;
        }
        for m in 0..3 {
            self.range_prep_bgs[m] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("radix_range_prep_bg_{m}")),
                layout: &self.range_prep_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.range_mode_bufs[m].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cull_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: draw_indirect_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.sort_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.compact_indirect_buf.as_entire_binding() },
                ],
            }));
        }
        self.bound_cull_meta = Some(cull_meta_buf.clone());
        self.bound_draw_indirect = Some(draw_indirect_buf.clone());
    }

    /// Indirectly compact ONLY the surviving P1 (`phase == 0`) or P2 (`phase == 1`) opaque splats
    /// directly into `opaque_vals_buf` (appending at `p1_opaque_count` during Phase 2!).
    pub fn encode_compact_opaque_clustered(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        phase: usize,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let (Some(bg_op), Some(prep_cl_bg), Some(range_bg)) = (
            &self.bg_cluster_opaque,
            &self.prep_cluster_bg,
            &self.range_prep_bgs[phase.min(1)],
        ) else {
            return;
        };
        let label = if phase == 0 {
            "radix_compact_opaque_p1"
        } else {
            "radix_compact_opaque_p2"
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: profiler.and_then(|p| p.compute_writes(label)),
        });
        pass.set_bind_group(0, range_bg, &[]);
        pass.set_pipeline(&self.range_prep_pipeline);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_bind_group(0, bg_op, &[]);
        pass.set_pipeline(&self.compact_count_pipeline);
        pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 0);

        pass.set_pipeline(&self.compact_scan_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 16);

        pass.set_bind_group(0, prep_cl_bg, &[]);
        pass.set_pipeline(&self.compact_spine_pipeline);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_bind_group(0, bg_op, &[]);
        pass.set_pipeline(&self.compact_add_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 16);

        pass.set_pipeline(&self.compact_scatter_pipeline);
        pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 0);
    }

    fn dispatch_2pass_packed_sort<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        bg_p0: &'a wgpu::BindGroup,
        bg_p1: &'a wgpu::BindGroup,
    ) {
        // Pass 0 (shift = 0): `(keys_b, vals_a)` -> `(keys_a, vals_b)`
        pass.set_bind_group(0, bg_p0, &[]);
        pass.set_pipeline(&self.histogram_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);
        pass.set_pipeline(&self.scan_blocks_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);
        pass.set_pipeline(&self.scan_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);
        pass.set_pipeline(&self.scan_l2_spine_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 48);
        pass.set_pipeline(&self.add_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);
        pass.set_pipeline(&self.add_spine_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);
        pass.set_pipeline(&self.scatter_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);

        // Pass 1 (shift = 8): `(keys_a, vals_b)` -> `vals_a` (writes ONLY final sorted `gid`s to `pool.sort_vals_buf`)
        pass.set_bind_group(0, bg_p1, &[]);
        pass.set_pipeline(&self.histogram_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);
        pass.set_pipeline(&self.scan_blocks_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);
        pass.set_pipeline(&self.scan_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);
        pass.set_pipeline(&self.scan_l2_spine_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 48);
        pass.set_pipeline(&self.add_l2_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);
        pass.set_pipeline(&self.add_spine_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);
        pass.set_pipeline(&self.scatter_vals_only_pipeline);
        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);
    }

    /// Indirectly compact ONLY surviving P1+P2 translucent + Track B splats into 16-bit radial depth
    /// keys + exact 32-bit `gid`s and run 2-Pass LSD Radix Sort (uniform 16-bit depth precision, zero `copy_back`!).
    pub fn encode_sort_clustered(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let (Some(bg_p0), Some(bg_p1), Some(bg_sort), Some(prep_cl_bg), Some(range_bg)) = (
            &self.bg_2pass_0,
            &self.bg_2pass_1,
            &self.bg_cluster_sortable,
            &self.prep_cluster_bg,
            &self.range_prep_bgs[2],
        ) else {
            return;
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_compact_clustered_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_compact")),
            });
            pass.set_bind_group(0, range_bg, &[]);
            pass.set_pipeline(&self.range_prep_pipeline);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_bind_group(0, bg_sort, &[]);
            pass.set_pipeline(&self.compact_count_pipeline);
            pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 0);

            pass.set_pipeline(&self.compact_scan_l2_pipeline);
            pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 16);

            pass.set_bind_group(0, prep_cl_bg, &[]);
            pass.set_pipeline(&self.compact_spine_pipeline);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_bind_group(0, bg_sort, &[]);
            pass.set_pipeline(&self.compact_add_l2_pipeline);
            pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 16);

            pass.set_pipeline(&self.compact_scatter_pipeline);
            pass.dispatch_workgroups_indirect(&self.compact_indirect_buf, 0);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_sort_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_sort")),
            });
            self.dispatch_2pass_packed_sort(&mut pass, bg_p0, bg_p1);
        }
    }

    /// Direct (non-clustered) implicit-`gid` two-stream compaction + 2-Pass Packed Single-Key LSD Sort
    /// used by `project_splats` / `project_splats_compact32` (never requires `sort_vals` pre-fill!).
    pub fn encode_sort_fast_2pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        padded_n: u32,
        compact_opaque: bool,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let (Some(bg_p0), Some(bg_p1), Some(bg_sort), Some(prep_bg)) = (
            &self.bg_2pass_0,
            &self.bg_2pass_1,
            &self.bg_direct_sortable_2pass,
            &self.prep_bg,
        ) else {
            return;
        };
        let total_blocks = (padded_n / RADIX_BLOCK_SIZE).max(1);
        let compact_l2 = total_blocks.div_ceil(RADIX_BLOCK_SIZE).max(1);

        if compact_opaque {
            if let Some(ref bg_op) = self.bg_opaque_implicit {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radix_compact_opaque_pass"),
                    timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_compact_opaque")),
                });
                pass.set_bind_group(0, bg_op, &[]);
                pass.set_pipeline(&self.compact_count_pipeline);
                pass.dispatch_workgroups(total_blocks, 1, 1);

                pass.set_pipeline(&self.compact_scan_l2_pipeline);
                pass.dispatch_workgroups(compact_l2, 1, 1);

                pass.set_bind_group(0, prep_bg, &[]);
                pass.set_pipeline(&self.compact_spine_pipeline);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_bind_group(0, bg_op, &[]);
                pass.set_pipeline(&self.compact_add_l2_pipeline);
                pass.dispatch_workgroups(compact_l2, 1, 1);

                pass.set_pipeline(&self.compact_scatter_pipeline);
                pass.dispatch_workgroups(total_blocks, 1, 1);
            }
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_sort_compact_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_compact")),
            });
            pass.set_bind_group(0, bg_sort, &[]);
            pass.set_pipeline(&self.compact_count_pipeline);
            pass.dispatch_workgroups(total_blocks, 1, 1);

            pass.set_pipeline(&self.compact_scan_l2_pipeline);
            pass.dispatch_workgroups(compact_l2, 1, 1);

            pass.set_bind_group(0, prep_bg, &[]);
            pass.set_pipeline(&self.compact_spine_pipeline);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_bind_group(0, bg_sort, &[]);
            pass.set_pipeline(&self.compact_add_l2_pipeline);
            pass.dispatch_workgroups(compact_l2, 1, 1);

            pass.set_pipeline(&self.compact_scatter_pipeline);
            pass.dispatch_workgroups(total_blocks, 1, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_sort_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_sort")),
            });
            self.dispatch_2pass_packed_sort(&mut pass, bg_p0, bg_p1);
        }
    }

    /// Encode full 4-pass 32-bit LSD Radix Sort with optional deterministic two-stream compaction:
    /// - When `compact_opaque == true`: deterministically compacts `keys == 0xFFFFFFFEu` into
    ///   `opaque_vals_buf` (preserving strictly increasing `splat_idx` order, skipping 4-pass sort!).
    /// - When `use_indirect == true`: deterministically compacts sortable `keys < 0xFFFFFFFEu`
    ///   (translucent + Track B VolumetricMedia) and runs 4-pass radix sort ONLY on those!
    pub fn encode_sort(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        padded_n: u32,
        use_indirect: bool,
        compact_opaque: bool,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let Some(ref bgs) = self.bg_passes else {
            return;
        };

        if use_indirect {
            if let Some(ref prep_bg) = self.prep_bg {
                let total_blocks = (padded_n / RADIX_BLOCK_SIZE).max(1);
                let compact_l2 = total_blocks.div_ceil(RADIX_BLOCK_SIZE).max(1);

                // Stream 1: Deterministic Opaque-EarlyZ compaction (`keys == 0xFFFFFFFEu` -> `opaque_vals_buf`)
                if compact_opaque {
                    if let Some(ref bg_op) = self.bg_opaque_compact {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("radix_compact_opaque_pass"),
                            timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_compact_opaque")),
                        });
                        pass.set_bind_group(0, bg_op, &[]);
                        pass.set_pipeline(&self.compact_count_pipeline);
                        pass.dispatch_workgroups(total_blocks, 1, 1);

                        pass.set_pipeline(&self.compact_scan_l2_pipeline);
                        pass.dispatch_workgroups(compact_l2, 1, 1);

                        pass.set_bind_group(0, prep_bg, &[]);
                        pass.set_pipeline(&self.compact_spine_pipeline);
                        pass.dispatch_workgroups(1, 1, 1);

                        pass.set_bind_group(0, bg_op, &[]);
                        pass.set_pipeline(&self.compact_add_l2_pipeline);
                        pass.dispatch_workgroups(compact_l2, 1, 1);

                        pass.set_pipeline(&self.compact_scatter_pipeline);
                        pass.dispatch_workgroups(total_blocks, 1, 1);
                    }
                }

                // Stream 2: Deterministic Sortable compaction (`keys < 0xFFFFFFFEu` -> `keys_a/vals_a`)
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radix_sort_compact_pass"),
                    timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_compact")),
                });
                pass.set_bind_group(0, &bgs[0], &[]);
                pass.set_pipeline(&self.compact_count_pipeline);
                pass.dispatch_workgroups(total_blocks, 1, 1);

                pass.set_pipeline(&self.compact_scan_l2_pipeline);
                pass.dispatch_workgroups(compact_l2, 1, 1);

                pass.set_bind_group(0, prep_bg, &[]);
                pass.set_pipeline(&self.compact_spine_pipeline);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_bind_group(0, &bgs[0], &[]);
                pass.set_pipeline(&self.compact_add_l2_pipeline);
                pass.dispatch_workgroups(compact_l2, 1, 1);

                pass.set_pipeline(&self.compact_scatter_pipeline);
                pass.dispatch_workgroups(total_blocks, 1, 1);

                pass.set_bind_group(0, &bgs[1], &[]);
                pass.set_pipeline(&self.compact_copy_back_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);
            }
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_sort_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("radix_sort")),
            });
            for bg in bgs.iter() {
                pass.set_bind_group(0, bg, &[]);

                pass.set_pipeline(&self.histogram_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);

                pass.set_pipeline(&self.scan_blocks_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);

                pass.set_pipeline(&self.scan_l2_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);

                pass.set_pipeline(&self.scan_l2_spine_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 48);

                pass.set_pipeline(&self.add_l2_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 32);

                pass.set_pipeline(&self.add_spine_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 16);

                pass.set_pipeline(&self.scatter_pipeline);
                pass.dispatch_workgroups_indirect(&self.indirect_args_buf, 0);
            }
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    fn encode_back_to_front_depth_key_is_strictly_monotonic_at_sub_millimeter_steps() {
        // Previously 15-bit linear over [0.1, 120.0] had step size ~0.00366, collapsing these depths!
        let depths = [15.0000f32, 15.0001, 15.0002, 15.0005, 15.0010, 120.0, 5000.0];
        for w in depths.windows(2) {
            let k_near = encode_back_to_front_depth_key_31(w[0]);
            let k_far = encode_back_to_front_depth_key_31(w[1]);
            assert!(
                k_far < k_near,
                "farther depth {} (key {:#x}) must sort before closer depth {} (key {:#x})",
                w[1],
                k_far,
                w[0],
                k_near
            );
            assert!(k_near <= 0x7FFF_FFFE);
            assert!(k_far <= 0x7FFF_FFFE);
        }
    }

    #[test]
    fn cpu_radix_sort_resolves_fine_depth_differences_and_preserves_stability() {
        let mut pairs = vec![
            (encode_back_to_front_depth_key_31(15.0001), 0u32),
            (encode_back_to_front_depth_key_31(15.0003), 1u32),
            (encode_back_to_front_depth_key_31(15.0002), 2u32),
            (encode_back_to_front_depth_key_31(15.0002), 3u32),
            (encode_back_to_front_depth_key_31(15.0000), 4u32),
        ];
        let mut scratch = Vec::new();
        radix_sort_31bit_pairs(&mut pairs, &mut scratch);
        let order: Vec<u32> = pairs.iter().map(|&(_, idx)| idx).collect();
        // Back-to-front: 15.0003 (1), 15.0002 (2 then 3 stably), 15.0001 (0), 15.0000 (4)
        assert_eq!(order, vec![1, 2, 3, 0, 4]);
    }

    #[test]
    fn gpu_radix_sort_sorts_65536_random_pairs() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let n = 65_536usize;
        let padded = GpuRadixSorter::padded_count(n);
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        let mut x = 0x1234_5678u32;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Exercise full 32-bit key space including partition bit 31 and 0xFFFF_FFFF sentinel
            let key = if i % 257 == 0 { 0xFFFF_FFFF } else { x };
            keys.push(key);
            vals.push(i as u32);
        }

        let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_keys"),
            contents: bytemuck::cast_slice(&keys),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let vals_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vals"),
            contents: bytemuck::cast_slice(&vals),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let mut sorter = GpuRadixSorter::new(&gpu.device);
        sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded, None);

        let rb_k = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_k"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_v"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sorter.encode_sort(&mut encoder, padded, false, false, None);
        encoder.copy_buffer_to_buffer(&keys_buf, 0, &rb_k, 0, (n * 4) as u64);
        encoder.copy_buffer_to_buffer(&vals_buf, 0, &rb_v, 0, (n * 4) as u64);
        gpu.queue.submit(Some(encoder.finish()));

        let sk = rb_k.slice(..);
        let sv = rb_v.slice(..);
        sk.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        let ok: Vec<u32> = bytemuck::cast_slice(&sk.get_mapped_range()).to_vec();
        let ov: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
        for i in 0..n {
            if i > 0 {
                assert!(ok[i - 1] <= ok[i]);
                if ok[i - 1] == ok[i] {
                    // Verify LSD radix sort stability!
                    assert!(ov[i - 1] < ov[i]);
                }
            }
            assert_eq!(keys[ov[i] as usize], ok[i]);
        }
    }

    #[test]
    fn gpu_radix_sort_two_stream_compacts_opaque_and_sorts_translucent() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let n = 4096usize;
        let padded = GpuRadixSorter::padded_count(n);
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        let mut expected_opaque = Vec::new();
        let mut expected_sorted = Vec::new();
        for i in 0..n {
            let k = match i % 7 {
                0 | 1 | 2 | 3 => {
                    expected_opaque.push(i as u32);
                    0xFFFF_FFFEu32
                }
                4 => 0xFFFF_FFFFu32, // culled
                5 => {
                    let dk = encode_back_to_front_depth_key_31(2.0 + ((i * 37) % 100) as f32 * 0.1);
                    expected_sorted.push((dk, i as u32));
                    dk
                }
                _ => {
                    let dk = 0x8000_0000u32
                        | encode_back_to_front_depth_key_31(5.0 + ((i * 19) % 50) as f32 * 0.2);
                    expected_sorted.push((dk, i as u32));
                    dk
                }
            };
            keys.push(k);
            vals.push(i as u32);
        }
        expected_sorted.sort_by_key(|&(k, idx)| (k, idx));

        let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_2s_keys"),
            contents: bytemuck::cast_slice(&keys),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let vals_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_2s_vals"),
            contents: bytemuck::cast_slice(&vals),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let mut sorter = GpuRadixSorter::new(&gpu.device);
        sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded, None);

        let rb_op = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_op"),
            size: (expected_opaque.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_k = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_2s_k"),
            size: (expected_sorted.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_2s_v"),
            size: (expected_sorted.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sorter.encode_sort(&mut encoder, padded, true, true, None);
        encoder.copy_buffer_to_buffer(
            sorter.opaque_vals_buf(),
            0,
            &rb_op,
            0,
            (expected_opaque.len() * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(&keys_buf, 0, &rb_k, 0, (expected_sorted.len() * 4) as u64);
        encoder.copy_buffer_to_buffer(&vals_buf, 0, &rb_v, 0, (expected_sorted.len() * 4) as u64);
        gpu.queue.submit(Some(encoder.finish()));

        let sop = rb_op.slice(..);
        let sk = rb_k.slice(..);
        let sv = rb_v.slice(..);
        sop.map_async(wgpu::MapMode::Read, |_| {});
        sk.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        let got_op: Vec<u32> = bytemuck::cast_slice(&sop.get_mapped_range()).to_vec();
        let got_k: Vec<u32> = bytemuck::cast_slice(&sk.get_mapped_range()).to_vec();
        let got_v: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
        assert_eq!(got_op, expected_opaque, "opaque compaction must preserve strict idx order");
        for (i, &(ek, ev)) in expected_sorted.iter().enumerate() {
            assert_eq!(got_k[i], ek);
            assert_eq!(got_v[i], ev);
        }
    }

    #[test]
    fn gpu_radix_sort_2pass_packed_single_key_sorts_across_small_and_large_slot_regimes() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        // Test Regime B (> 65,536 total slots, <= 65,536 translucent splats, zero pre-filled vals_buf!)
        let n = 70_000usize;
        let padded = GpuRadixSorter::padded_count(n);
        let mut keys = vec![0xFFFF_FFFFu32; padded as usize];
        let mut expected_opaque = Vec::new();
        let mut expected_trans: Vec<(f32, bool, u32)> = Vec::new();

        for i in 0..n {
            match i % 11 {
                0..=6 => {
                    keys[i] = 0xFFFF_FFFEu32;
                    expected_opaque.push(i as u32);
                }
                7 | 8 => {
                    keys[i] = 0xFFFF_FFFFu32;
                }
                9 => {
                    // Legacy opaque sorted (bit 31 = 0), well-separated depths
                    let d = 1.0 + ((i * 73) % 400) as f32 * 0.25;
                    keys[i] = encode_back_to_front_depth_key_31(d);
                    expected_trans.push((d, false, i as u32));
                }
                _ => {
                    // Unified translucent/vol (bit 31 = 1)
                    let d = 0.5 + ((i * 41) % 500) as f32 * 0.20;
                    keys[i] = 0x8000_0000u32 | encode_back_to_front_depth_key_31(d);
                    expected_trans.push((d, true, i as u32));
                }
            }
        }

        let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_2pass_keys"),
            contents: bytemuck::cast_slice(&keys),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        // Intentionally zero-filled `vals_buf` to prove implicit `gid` generation works without `project_splats` writing `sort_vals`!
        let vals_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_2pass_vals_zero"),
            size: (padded as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut sorter = GpuRadixSorter::new(&gpu.device);
        sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded, None);

        let rb_op = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_2pass_op"),
            size: (expected_opaque.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_2pass_v"),
            size: (expected_trans.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sorter.encode_sort_fast_2pass(&mut encoder, padded, true, None);
        encoder.copy_buffer_to_buffer(
            sorter.opaque_vals_buf(),
            0,
            &rb_op,
            0,
            (expected_opaque.len() * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &vals_buf,
            0,
            &rb_v,
            0,
            (expected_trans.len() * 4) as u64,
        );
        gpu.queue.submit(Some(encoder.finish()));

        let sop = rb_op.slice(..);
        let sv = rb_v.slice(..);
        sop.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        let got_op: Vec<u32> = bytemuck::cast_slice(&sop.get_mapped_range()).to_vec();
        let got_v: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
        assert_eq!(got_op, expected_opaque);

        // Verify partition bit 0 comes before partition bit 1, and within each partition depths are non-increasing
        // (and ties preserve strictly increasing `gid` stability!)
        let mut prev_part = false;
        let mut prev_d = f32::INFINITY;
        let mut prev_gid = 0u32;
        for (rank, &gid) in got_v.iter().enumerate() {
            let k = keys[gid as usize];
            assert!(k < 0xFFFF_FFFE, "sorted slot must be valid sortable key");
            let part = (k >> 31) != 0;
            let dist_bits = (!k) & 0x7FFF_FFFF;
            let d = f32::from_bits(dist_bits);
            if rank > 0 {
                if !part && prev_part {
                    panic!("partition 0 appeared after partition 1 at rank {rank}");
                }
                if part == prev_part {
                    assert!(
                        d <= prev_d + 1e-3,
                        "back-to-front violation at rank {rank}: d={d} > prev_d={prev_d}"
                    );
                    if (d - prev_d).abs() < 1e-6 {
                        assert!(gid > prev_gid, "tie-break stability violated: {gid} <= {prev_gid}");
                    }
                }
            }
            prev_part = part;
            prev_d = d;
            prev_gid = gid;
        }
    }

    #[test]
    fn gpu_radix_sort_4pass_preserves_all_ids_above_65536() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut sorter = GpuRadixSorter::new(&gpu.device);
        for &n in &[65_536usize, 65_792, 131_072] {
            let padded = GpuRadixSorter::padded_count(n);
            let keys = vec![42u32; padded as usize];
            let vals: Vec<u32> = (1..=(padded)).collect();
            let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test_4p_keys"),
                contents: bytemuck::cast_slice(&keys),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let vals_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test_4p_vals"),
                contents: bytemuck::cast_slice(&vals),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_4p_rb_v"),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded, None);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            sorter.encode_sort(&mut enc, padded, false, false, None);
            enc.copy_buffer_to_buffer(&vals_buf, 0, &rb_v, 0, (n * 4) as u64);
            gpu.queue.submit(Some(enc.finish()));
            let sv = rb_v.slice(..);
            sv.map_async(wgpu::MapMode::Read, |_| {});
            gpu.device.poll(wgpu::Maintain::Wait);
            let got: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
            let wrong = got
                .iter()
                .enumerate()
                .filter(|&(i, &v)| v != (i as u32 + 1))
                .count();
            assert_eq!(wrong, 0, "4-pass sort lost {wrong} IDs at N={n}");
        }
    }

    #[test]
    fn gpu_radix_sort_2pass_preserves_depth_order_across_65536_boundary() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let total_cap = 131_072usize;
        let padded = GpuRadixSorter::padded_count(total_cap);
        let mut sorter = GpuRadixSorter::new(&gpu.device);
        for &vis_n in &[65_536usize, 65_537, 131_072] {
            let mut keys = vec![0xFFFF_FFFFu32; padded as usize];
            // Exact review repro: ID 0 at 10.1 m, ID 1 at 10.4 m, rest at 2.0 m.
            // Back-to-front must ALWAYS place ID 1 (10.4 m) before ID 0 (10.1 m)!
            keys[0] = 0x8000_0000u32 | encode_back_to_front_depth_key_31(10.1);
            keys[1] = 0x8000_0000u32 | encode_back_to_front_depth_key_31(10.4);
            let k_other = 0x8000_0000u32 | encode_back_to_front_depth_key_31(2.0);
            for slot in keys.iter_mut().take(vis_n).skip(2) {
                *slot = k_other;
            }
            let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test_2p_boundary_keys"),
                contents: bytemuck::cast_slice(&keys),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let vals_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_2p_boundary_vals"),
                size: (padded as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_2p_boundary_rb"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded, None);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            sorter.encode_sort_fast_2pass(&mut enc, padded, false, None);
            enc.copy_buffer_to_buffer(&vals_buf, 0, &rb_v, 0, 16);
            gpu.queue.submit(Some(enc.finish()));
            let sv = rb_v.slice(..);
            sv.map_async(wgpu::MapMode::Read, |_| {});
            gpu.device.poll(wgpu::Maintain::Wait);
            let top4: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
            assert_eq!(
                &top4[..2],
                &[1u32, 0u32],
                "2-pass translucent depth order flipped at vis_n={vis_n}: got {:?}",
                &top4[..2]
            );
        }
    }
}
