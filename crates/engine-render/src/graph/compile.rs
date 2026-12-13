use crate::graph::builder::{BufferNode, RenderGraphBuilder, TextureNode};
use crate::graph::handle::{RgAccess, RgPassFlags};
use crate::graph::pool::LifetimeInterval;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Compiled metadata for one virtual texture after dead-pass culling and topological sorting.
#[derive(Clone, Debug)]
pub struct CompiledTexture {
    pub is_imported: bool,
    pub is_extracted: bool,
    pub required_usage: wgpu::TextureUsages,
    pub lifetime: Option<LifetimeInterval>,
}

/// Compiled metadata for one virtual buffer after dead-pass culling and topological sorting.
#[derive(Clone, Debug)]
pub struct CompiledBuffer {
    pub is_imported: bool,
    pub required_usage: wgpu::BufferUsages,
    pub lifetime: Option<LifetimeInterval>,
}

/// Summary statistics from RenderGraph compilation (exposed to unit tests & observability).
#[derive(Clone, Debug, Default)]
pub struct GraphStats {
    pub total_passes: usize,
    pub live_passes: usize,
    pub culled_passes: usize,
    pub live_pass_names: Vec<&'static str>,
    pub culled_pass_names: Vec<&'static str>,
    pub live_transient_textures: usize,
    pub live_transient_buffers: usize,
}

/// Output of the RenderGraph compiler prior to physical allocation and GPU encoding.
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    /// Pass indices (into `builder.passes`) in deterministic topological execution order.
    pub exec_order: Vec<usize>,
    pub live_mask: Vec<bool>,
    pub textures: Vec<CompiledTexture>,
    pub buffers: Vec<CompiledBuffer>,
    pub stats: GraphStats,
}

fn merge_access(a: RgAccess, b: RgAccess) -> RgAccess {
    if a == b {
        a
    } else {
        RgAccess::ReadWrite
    }
}

pub(crate) fn compile_graph(builder: &RenderGraphBuilder<'_>) -> CompiledGraph {
    let num_passes = builder.passes.len();
    let num_tex = builder.textures.len();
    let num_buf = builder.buffers.len();

    let mut extracted_tex = vec![false; num_tex];
    for &(tid, _) in &builder.extractions {
        if let Some(slot) = extracted_tex.get_mut(tid.0 as usize) {
            *slot = true;
        }
    }

    let tex_imported: Vec<bool> = builder
        .textures
        .iter()
        .map(|t| matches!(t, TextureNode::Imported { .. }))
        .collect();
    let buf_imported: Vec<bool> = builder
        .buffers
        .iter()
        .map(|b| matches!(b, BufferNode::Imported(_)))
        .collect();

    // 1. Infer RAW / WAW / WAR dependency edges + explicit pass dependencies
    //    Uses flat resource-indexed tables + reusable scratch vectors (zero HashMap/HashSet churn!).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_passes];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_passes];
    // Since every inferred/explicit edge added during pass `p_idx` targets `to = p_idx`,
    // stamping `edge_seen_at_pass[from] = p_idx` deduplicates `(from, p_idx)` in O(1) with zero hashing.
    let mut edge_seen_at_pass: Vec<usize> = vec![usize::MAX; num_passes];

    let mut tex_last_writer: Vec<Option<usize>> = vec![None; num_tex];
    let mut buf_last_writer: Vec<Option<usize>> = vec![None; num_buf];
    let mut tex_readers: Vec<Vec<usize>> = vec![Vec::new(); num_tex];
    let mut buf_readers: Vec<Vec<usize>> = vec![Vec::new(); num_buf];

    let mut tex_access_scratch: Vec<Option<RgAccess>> = vec![None; num_tex];
    let mut buf_access_scratch: Vec<Option<RgAccess>> = vec![None; num_buf];
    let mut touched_tex: Vec<usize> = Vec::with_capacity(16);
    let mut touched_buf: Vec<usize> = Vec::with_capacity(16);

    // Also track which passes are cull roots
    let mut is_cull_root = vec![false; num_passes];

    for (p_idx, pass) in builder.passes.iter().enumerate() {
        if pass.flags.contains(RgPassFlags::NEVER_CULL) {
            is_cull_root[p_idx] = true;
        }

        // Deduplicate & merge accesses to the same resource within one pass
        touched_tex.clear();
        for a in &pass.tex_accesses {
            let i = a.id.0 as usize;
            if i < num_tex {
                let acc = a.usage.access();
                match tex_access_scratch[i] {
                    Some(cur) => tex_access_scratch[i] = Some(merge_access(cur, acc)),
                    None => {
                        tex_access_scratch[i] = Some(acc);
                        touched_tex.push(i);
                    }
                }
            }
        }
        touched_buf.clear();
        for a in &pass.buf_accesses {
            let i = a.id.0 as usize;
            if i < num_buf {
                let acc = a.usage.access();
                match buf_access_scratch[i] {
                    Some(cur) => buf_access_scratch[i] = Some(merge_access(cur, acc)),
                    None => {
                        buf_access_scratch[i] = Some(acc);
                        touched_buf.push(i);
                    }
                }
            }
        }

        // Sort touched indices (Tex ascending, then Buf ascending) for bit-identical edge construction
        touched_tex.sort_unstable();
        touched_buf.sort_unstable();

        for &i in &touched_tex {
            let acc = tex_access_scratch[i].take().unwrap();
            if acc.is_write() && (tex_imported[i] || extracted_tex[i]) {
                is_cull_root[p_idx] = true;
            }
            if acc.is_read() {
                if let Some(w) = tex_last_writer[i] {
                    if w != p_idx && w < num_passes && edge_seen_at_pass[w] != p_idx {
                        edge_seen_at_pass[w] = p_idx;
                        succs[w].push(p_idx);
                        preds[p_idx].push(w);
                    }
                }
            }
            if acc.is_write() {
                if let Some(w) = tex_last_writer[i] {
                    if w != p_idx && w < num_passes && edge_seen_at_pass[w] != p_idx {
                        edge_seen_at_pass[w] = p_idx;
                        succs[w].push(p_idx);
                        preds[p_idx].push(w);
                    }
                }
                for &r in &tex_readers[i] {
                    if r != p_idx && r < num_passes && edge_seen_at_pass[r] != p_idx {
                        edge_seen_at_pass[r] = p_idx;
                        succs[r].push(p_idx);
                        preds[p_idx].push(r);
                    }
                }
                tex_last_writer[i] = Some(p_idx);
                tex_readers[i].clear();
            } else {
                tex_readers[i].push(p_idx);
            }
        }

        for &i in &touched_buf {
            let acc = buf_access_scratch[i].take().unwrap();
            if acc.is_write() && buf_imported[i] {
                is_cull_root[p_idx] = true;
            }
            if acc.is_read() {
                if let Some(w) = buf_last_writer[i] {
                    if w != p_idx && w < num_passes && edge_seen_at_pass[w] != p_idx {
                        edge_seen_at_pass[w] = p_idx;
                        succs[w].push(p_idx);
                        preds[p_idx].push(w);
                    }
                }
            }
            if acc.is_write() {
                if let Some(w) = buf_last_writer[i] {
                    if w != p_idx && w < num_passes && edge_seen_at_pass[w] != p_idx {
                        edge_seen_at_pass[w] = p_idx;
                        succs[w].push(p_idx);
                        preds[p_idx].push(w);
                    }
                }
                for &r in &buf_readers[i] {
                    if r != p_idx && r < num_passes && edge_seen_at_pass[r] != p_idx {
                        edge_seen_at_pass[r] = p_idx;
                        succs[r].push(p_idx);
                        preds[p_idx].push(r);
                    }
                }
                buf_last_writer[i] = Some(p_idx);
                buf_readers[i].clear();
            } else {
                buf_readers[i].push(p_idx);
            }
        }

        for &dep in &pass.explicit_deps {
            let from = dep.0 as usize;
            if from != p_idx && from < num_passes && edge_seen_at_pass[from] != p_idx {
                edge_seen_at_pass[from] = p_idx;
                succs[from].push(p_idx);
                preds[p_idx].push(from);
            }
        }
    }

    // 2. Dead-pass culling via reverse-BFS from all cull roots
    let mut live_mask = vec![false; num_passes];
    let mut q = VecDeque::new();
    for (p_idx, &root) in is_cull_root.iter().enumerate() {
        if root {
            live_mask[p_idx] = true;
            q.push_back(p_idx);
        }
    }
    while let Some(cur) = q.pop_front() {
        for &pred in &preds[cur] {
            if !live_mask[pred] {
                live_mask[pred] = true;
                q.push_back(pred);
            }
        }
    }

    // 3. Deterministic Kahn topological sort over surviving passes
    let mut in_degree = vec![0usize; num_passes];
    let mut live_count = 0usize;
    for p_idx in 0..num_passes {
        if !live_mask[p_idx] {
            continue;
        }
        live_count += 1;
        for &pred in &preds[p_idx] {
            if live_mask[pred] {
                in_degree[p_idx] += 1;
            }
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for p_idx in 0..num_passes {
        if live_mask[p_idx] && in_degree[p_idx] == 0 {
            ready.push(Reverse(p_idx));
        }
    }

    let mut exec_order = Vec::with_capacity(live_count);
    while let Some(Reverse(p_idx)) = ready.pop() {
        exec_order.push(p_idx);
        for &next in &succs[p_idx] {
            if !live_mask[next] {
                continue;
            }
            in_degree[next] -= 1;
            if in_degree[next] == 0 {
                ready.push(Reverse(next));
            }
        }
    }

    assert_eq!(
        exec_order.len(),
        live_count,
        "RenderGraph cycle detected among live passes (resolved {} / {})",
        exec_order.len(),
        live_count
    );

    // 4. Usage unioning & lifetime interval calculation over surviving passes
    let mut textures: Vec<CompiledTexture> = (0..num_tex)
        .map(|i| CompiledTexture {
            is_imported: tex_imported[i],
            is_extracted: extracted_tex[i],
            required_usage: if extracted_tex[i] {
                wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            },
            lifetime: None,
        })
        .collect();

    let mut buffers: Vec<CompiledBuffer> = (0..num_buf)
        .map(|i| CompiledBuffer {
            is_imported: buf_imported[i],
            required_usage: wgpu::BufferUsages::empty(),
            lifetime: None,
        })
        .collect();

    for (exec_idx, &p_idx) in exec_order.iter().enumerate() {
        let pass = &builder.passes[p_idx];
        for a in &pass.tex_accesses {
            let ti = a.id.0 as usize;
            if let Some(ct) = textures.get_mut(ti) {
                ct.required_usage |= a.usage.wgpu_usage();
                ct.lifetime = Some(match ct.lifetime {
                    None => LifetimeInterval {
                        first: exec_idx,
                        last: exec_idx,
                    },
                    Some(iv) => LifetimeInterval {
                        first: iv.first.min(exec_idx),
                        last: iv.last.max(exec_idx),
                    },
                });
            }
        }
        for a in &pass.buf_accesses {
            let bi = a.id.0 as usize;
            if let Some(cb) = buffers.get_mut(bi) {
                cb.required_usage |= a.usage.wgpu_usage();
                cb.lifetime = Some(match cb.lifetime {
                    None => LifetimeInterval {
                        first: exec_idx,
                        last: exec_idx,
                    },
                    Some(iv) => LifetimeInterval {
                        first: iv.first.min(exec_idx),
                        last: iv.last.max(exec_idx),
                    },
                });
            }
        }
    }

    // Extracted textures must remain intact past the final pass so no later pass aliases them.
    for ct in &mut textures {
        if ct.is_extracted {
            if let Some(ref mut iv) = ct.lifetime {
                iv.last = usize::MAX;
            }
        }
    }

    let live_pass_names: Vec<&'static str> = exec_order
        .iter()
        .map(|&idx| builder.passes[idx].name)
        .collect();
    let culled_pass_names: Vec<&'static str> = (0..num_passes)
        .filter(|&i| !live_mask[i])
        .map(|i| builder.passes[i].name)
        .collect();

    let live_transient_textures = textures
        .iter()
        .filter(|t| !t.is_imported && t.lifetime.is_some())
        .count();
    let live_transient_buffers = buffers
        .iter()
        .filter(|b| !b.is_imported && b.lifetime.is_some())
        .count();

    let stats = GraphStats {
        total_passes: num_passes,
        live_passes: live_count,
        culled_passes: num_passes.saturating_sub(live_count),
        live_pass_names,
        culled_pass_names,
        live_transient_textures,
        live_transient_buffers,
    };

    CompiledGraph {
        exec_order,
        live_mask,
        textures,
        buffers,
        stats,
    }
}
