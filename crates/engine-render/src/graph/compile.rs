use crate::graph::builder::{BufferNode, RenderGraphBuilder, TextureNode};
use crate::graph::handle::{RgAccess, RgPassFlags};
use crate::graph::pool::LifetimeInterval;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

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

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ResKey {
    Tex(u32),
    Buf(u32),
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
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_passes];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_passes];
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();

    let mut add_edge = |from: usize, to: usize| {
        if from != to && from < num_passes && to < num_passes && edge_set.insert((from, to)) {
            succs[from].push(to);
            preds[to].push(from);
        }
    };

    let mut last_writer: HashMap<ResKey, usize> = HashMap::new();
    let mut readers_since_write: HashMap<ResKey, Vec<usize>> = HashMap::new();

    // Also track which passes are cull roots
    let mut is_cull_root = vec![false; num_passes];

    for (p_idx, pass) in builder.passes.iter().enumerate() {
        if pass.flags.contains(RgPassFlags::NEVER_CULL) {
            is_cull_root[p_idx] = true;
        }

        // Deduplicate & merge accesses to the same resource within one pass
        let mut combined: HashMap<ResKey, RgAccess> = HashMap::new();
        for a in &pass.tex_accesses {
            let k = ResKey::Tex(a.id.0);
            let acc = a.usage.access();
            combined
                .entry(k)
                .and_modify(|cur| *cur = merge_access(*cur, acc))
                .or_insert(acc);
        }
        for a in &pass.buf_accesses {
            let k = ResKey::Buf(a.id.0);
            let acc = a.usage.access();
            combined
                .entry(k)
                .and_modify(|cur| *cur = merge_access(*cur, acc))
                .or_insert(acc);
        }

        // Sort keys for 100% deterministic edge construction
        let mut sorted_keys: Vec<(ResKey, RgAccess)> = combined.into_iter().collect();
        sorted_keys.sort_by_key(|(k, _)| match *k {
            ResKey::Tex(i) => (0u8, i),
            ResKey::Buf(i) => (1u8, i),
        });

        for (k, acc) in sorted_keys {
            if acc.is_write() {
                match k {
                    ResKey::Tex(ti) => {
                        let i = ti as usize;
                        if i < num_tex && (tex_imported[i] || extracted_tex[i]) {
                            is_cull_root[p_idx] = true;
                        }
                    }
                    ResKey::Buf(bi) => {
                        let i = bi as usize;
                        if i < num_buf && buf_imported[i] {
                            is_cull_root[p_idx] = true;
                        }
                    }
                }
            }

            if acc.is_read() {
                if let Some(&w) = last_writer.get(&k) {
                    add_edge(w, p_idx); // RAW
                }
            }
            if acc.is_write() {
                if let Some(&w) = last_writer.get(&k) {
                    add_edge(w, p_idx); // WAW
                }
                if let Some(readers) = readers_since_write.get(&k) {
                    for &r in readers {
                        add_edge(r, p_idx); // WAR
                    }
                }
                last_writer.insert(k, p_idx);
                readers_since_write.remove(&k);
            } else {
                readers_since_write.entry(k).or_default().push(p_idx);
            }
        }

        for &dep in &pass.explicit_deps {
            add_edge(dep.0 as usize, p_idx);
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
