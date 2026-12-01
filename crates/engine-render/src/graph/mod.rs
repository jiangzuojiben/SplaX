pub mod bind_cache;
pub mod blackboard;
pub mod builder;
pub mod compile;
pub mod execute;
pub mod handle;
pub mod pool;

pub use bind_cache::{BindGroupCache, BindGroupCacheStats, PhysicalBindingKey};
pub use blackboard::{FrameResolutionConfig, RgBlackboard};
pub use builder::{ExternalTexture, RenderGraphBuilder, RgPassBuilder};
pub use compile::{CompiledBuffer, CompiledGraph, CompiledTexture, GraphStats};
pub use execute::{ExecutionResult, RgPassContext, RgPassResources};
pub use handle::{
    ExtractionSlot, LayoutKey, PhysicalId, RgAccess, RgBufferDesc, RgBufferId, RgBufferUse,
    RgPassFlags, RgPassId, RgTextureDesc, RgTextureId, RgTextureUse,
};
pub use pool::{
    ExtractedTargets, LifetimeInterval, RetainedBuffer, RetainedTexture, TransientPoolStats,
    TransientResourcePool,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::context::GpuContext;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn dead_pass_culling_removes_unused_lighting_shadows_gi_and_bloom() {
        let mut graph = RenderGraphBuilder::new();
        let gbuf_normal = graph.create_texture(RgTextureDesc::d2(
            "gbuf_normal",
            128,
            128,
            wgpu::TextureFormat::Rg16Float,
        ));
        let shadow_map = graph.create_texture(RgTextureDesc::d2(
            "shadow_map",
            256,
            256,
            wgpu::TextureFormat::Depth32Float,
        ));
        let gi_tex = graph.create_texture(RgTextureDesc::d2(
            "gi_tex",
            128,
            128,
            wgpu::TextureFormat::Rgba16Float,
        ));
        let hdr_lit = graph.create_texture(RgTextureDesc::d2(
            "hdr_lit",
            128,
            128,
            wgpu::TextureFormat::Rgba16Float,
        ));
        let bloom_tex = graph.create_texture(RgTextureDesc::d2(
            "bloom_tex",
            64,
            64,
            wgpu::TextureFormat::Rgba16Float,
        ));
        let final_out = graph.create_texture(RgTextureDesc::d2(
            "final_out",
            128,
            128,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));

        graph.add_pass("shadow_pass", RgPassFlags::NONE, |pb| {
            pb.depth_target(shadow_map);
        }, |_| {});
        graph.add_pass("gbuffer_pass", RgPassFlags::NONE, |pb| {
            pb.color_target(gbuf_normal);
        }, |_| {});
        graph.add_pass("gi_pass", RgPassFlags::NONE, |pb| {
            pb.sample_tex(gbuf_normal).storage_tex_write(gi_tex);
        }, |_| {});
        graph.add_pass("lighting_pass", RgPassFlags::NONE, |pb| {
            pb.sample_tex(gbuf_normal)
                .sample_tex(shadow_map)
                .sample_tex(gi_tex)
                .color_target(hdr_lit);
        }, |_| {});
        graph.add_pass("bloom_pass", RgPassFlags::NONE, |pb| {
            pb.sample_tex(hdr_lit).color_target(bloom_tex);
        }, |_| {});
        // DebugView::Normals only samples gbuf_normal, ignoring shadows/GI/lighting/bloom!
        graph.add_pass("debug_normals_resolve", RgPassFlags::NONE, |pb| {
            pb.sample_tex(gbuf_normal).color_target(final_out);
        }, |_| {});
        graph.extract_texture(final_out, ExtractionSlot::Custom(1));

        let compiled = graph.compile();
        assert_eq!(
            compiled.stats.live_pass_names,
            vec!["gbuffer_pass", "debug_normals_resolve"]
        );
        assert_eq!(compiled.stats.culled_passes, 4);
        assert!(compiled.textures[shadow_map.0 as usize].lifetime.is_none());
        assert!(compiled.textures[gi_tex.0 as usize].lifetime.is_none());
        assert!(compiled.textures[hdr_lit.0 as usize].lifetime.is_none());
        assert!(compiled.textures[bloom_tex.0 as usize].lifetime.is_none());
        // Extracted texture must have COPY_SRC unioned automatically
        assert!(compiled.textures[final_out.0 as usize]
            .required_usage
            .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT));
    }

    #[test]
    fn topo_sort_respects_raw_war_waw_and_never_cull() {
        let mut graph = RenderGraphBuilder::new();
        let t_a = graph.create_texture(RgTextureDesc::d2("a", 64, 64, wgpu::TextureFormat::Rgba16Float));
        let t_b = graph.create_texture(RgTextureDesc::d2("b", 64, 64, wgpu::TextureFormat::Rgba16Float));

        let p0 = graph.add_pass("produce_a", RgPassFlags::NONE, |pb| {
            pb.color_target(t_a);
        }, |_| {});
        let _p1 = graph.add_pass("side_effect", RgPassFlags::NEVER_CULL, |pb| {
            pb.depends_on(p0);
        }, |_| {});
        let _p2 = graph.add_pass("consume_a_write_b", RgPassFlags::NONE, |pb| {
            pb.sample_tex(t_a).color_target(t_b);
        }, |_| {});
        let _p3 = graph.add_pass("overwrite_a", RgPassFlags::NEVER_CULL, |pb| {
            // WAR after consume_a_write_b
            pb.color_target(t_a);
        }, |_| {});
        graph.extract_texture(t_b, ExtractionSlot::Custom(2));

        let compiled = graph.compile();
        assert_eq!(
            compiled.stats.live_pass_names,
            vec!["produce_a", "side_effect", "consume_a_write_b", "overwrite_a"]
        );
    }

    #[test]
    fn headless_transient_aliasing_pooling_eviction_and_bind_cache() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut pool = TransientResourcePool::new();
        let mut bind_cache = BindGroupCache::new();
        let mut extracted = ExtractedTargets::default();

        // Build a 3-stage chain: t0 -> t1 -> t2 (all identical 64x64 Rgba16Float).
        // t0 lifetime = [0, 1], t1 lifetime = [1, 2], t2 lifetime = [2, MAX (extracted)].
        // Because t0 ([0, 1]) and t2 ([2, MAX]) do NOT overlap, t2 MUST alias t0's physical texture!
        let pids: Rc<RefCell<Vec<PhysicalId>>> = Rc::new(RefCell::new(Vec::new()));
        {
            let mut graph = RenderGraphBuilder::new();
            let desc = |lbl| RgTextureDesc::d2(lbl, 64, 64, wgpu::TextureFormat::Rgba16Float);
            let t0 = graph.create_texture(desc("t0"));
            let t1 = graph.create_texture(desc("t1"));
            let t2 = graph.create_texture(desc("t2"));
            graph.extract_texture(t2, ExtractionSlot::Custom(99));

            let pids_c = pids.clone();
            graph.add_pass("p0", RgPassFlags::NONE, |pb| {
                pb.color_target(t0).copy_src_tex(t0);
            }, move |ctx| {
                pids_c.borrow_mut().push(ctx.resources.texture_physical_id(t0).0);
            });
            let pids_c = pids.clone();
            graph.add_pass("p1", RgPassFlags::NONE, |pb| {
                pb.sample_tex(t0).color_target(t1);
            }, move |ctx| {
                pids_c.borrow_mut().push(ctx.resources.texture_physical_id(t1).0);
            });
            let pids_c = pids.clone();
            graph.add_pass("p2", RgPassFlags::NONE, |pb| {
                pb.sample_tex(t1).color_target(t2);
            }, move |ctx| {
                pids_c.borrow_mut().push(ctx.resources.texture_physical_id(t2).0);
            });

            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let exec = graph.execute(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &mut pool,
                &mut bind_cache,
                &mut extracted,
            );
            gpu.queue.submit(Some(encoder.finish()));

            let recorded = pids.borrow();
            assert_eq!(recorded.len(), 3);
            assert_ne!(recorded[0], recorded[1], "Overlapping t0 & t1 must use distinct textures");
            assert_eq!(recorded[0], recorded[2], "Non-overlapping t0 & t2 should alias the same pooled texture");
            assert_eq!(exec.pool_stats.textures_aliased_this_frame, 1);
            assert_eq!(exec.pool_stats.pooled_textures, 2);
            assert!(extracted.get(ExtractionSlot::Custom(99)).is_some());
        }

        // Verify LRU eviction drops unused textures after 60 idle frames
        for _ in 0..62 {
            pool.begin_frame();
            pool.end_frame_evict(60);
        }
        assert_eq!(pool.last_stats().pooled_textures, 0);

        // Verify BindGroupCache hits & invalidation on generation bump
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_u"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let lk = LayoutKey::next();
        let bid = PhysicalId::next();
        let make_bg = || {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test_bg"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            })
        };

        let k1 = [PhysicalBindingKey::buffer(bid, 1)];
        let bg_a = bind_cache.get_or_create(lk, &k1, make_bg);
        let bg_b = bind_cache.get_or_create(lk, &k1, make_bg);
        assert!(std::sync::Arc::ptr_eq(&bg_a, &bg_b));
        assert_eq!(bind_cache.stats().hits, 1);
        assert_eq!(bind_cache.stats().misses, 1);

        let k2 = [PhysicalBindingKey::buffer(bid, 2)];
        let bg_c = bind_cache.get_or_create(lk, &k2, make_bg);
        assert!(!std::sync::Arc::ptr_eq(&bg_a, &bg_c));
        assert_eq!(bind_cache.stats().misses, 2);
    }
}
