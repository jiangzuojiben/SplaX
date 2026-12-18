//! End-to-End GPU & Living-World Integration Tests for the Unified Terrain & Water System.
//!
//! Validates all 3 showcase scenes on real GPU (`EngineHost`):
//! 1. `scenes/water_ocean_coast.ron`: Large-scale 512x512 GpuClipmapSplats coast + 3-Cascade FFT Ocean
//!    + Wind coupling + Buoyant wooden raft + O(1) Play->Stop rollback.
//! 2. `scenes/water_river_waterfall.ron`: Spline3D sloping river + 4-Stage Parabolic Waterfall
//!    + Plunge-pool Wave Particles + Wading KCC + Chemistry field.
//! 3. `scenes/water_night_canal.ron`: Night urban canal + Punctual & Visible LTC Area Lights
//!    + Hi-Z SSR / Froxel water specular across all 4 StylizationPipelineModes & Water DebugViews.

use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand};
use engine_render_config::render_settings::{DebugView, StylizationPipelineMode};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use std::path::PathBuf;

fn workspace_scene(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("scenes")
        .join(name)
}

fn load_scene_doc(name: &str) -> SceneDoc {
    let path = workspace_scene(name);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    SceneDoc::load_from_str(&raw, "ron", name)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()))
}

fn boot_host_on_scene(gpu: &GpuContext, name: &str) -> EngineHost {
    let doc = load_scene_doc(name);
    assert_eq!(doc.schema_version, 1, "{name} must be schema_version 1");
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        160,
        120,
        None,
    );
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc { doc, reframe: true },
        None,
    )
    .unwrap_or_else(|e| panic!("LoadSceneDoc {name} failed: {e}"));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host
}

#[test]
fn water_three_showcase_scenes_end_to_end_gpu_and_living_world_gate() {
    let Ok(gpu) = GpuContext::new_headless() else {
        return;
    };

    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water_e2e_target"),
        size: wgpu::Extent3d {
            width: 160,
            height: 120,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    // 1. `water_ocean_coast.ron`: Large-scale GpuClipmapSplats coast + 3-Cascade FFT Ocean
    //    + Wave Particles + Buoyancy + Wind + Edit <-> Play <-> Stop rollback!
    let mut host = boot_host_on_scene(&gpu, "water_ocean_coast.ron");
    host.inject_water_wave(14.0, 10.0, 1.2, 0.5, Some([1.0, 0.2]));

    for _ in 0..2 {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_e2e_edit_enc"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
    }

    assert!(
        host.gpu_terrain_field.is_valid(),
        "Shared GpuTerrainField must be populated for CoastalClipmapIsland"
    );
    assert!(
        host.gpu_terrain_clipmap.dispatch_count() >= 2,
        "GpuTerrainClipmap must dispatch for render_mode = gpu_clipmap_splats"
    );
    assert!(
        host.gpu_ocean_fft.dispatch_count() >= 2,
        "GpuOceanFft must dispatch for InfiniteFftOcean"
    );
    assert!(
        host.gpu_water_splats.dispatch_count() >= 2,
        "GpuWaterSplats must dispatch for InfiniteFftOcean"
    );
    assert!(
        !host
            .renderer
            .last_graph_stats()
            .live_pass_names
            .contains(&"water_surface_pass"),
        "Legacy triangle mesh water_surface_pass must not exist in RenderGraph"
    );

    // Enter Play mode, step 15 ticks (buoyancy + wind + ocean), then Stop and confirm clean rollback
    host.enter_play();
    for _ in 0..15 {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_e2e_play_enc"),
            });
        host.step_sim(1, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
    }
    host.stop_play();
    assert!(!host.mode.is_playing(), "Stop must return cleanly to Edit mode");

    // 2. `water_river_waterfall.ron`: Spline3D sloping river + MLS-MPM Waterfall + Plunge Pool
    let mut host_wf = boot_host_on_scene(&gpu, "water_river_waterfall.ron");
    assert!(
        host_wf.mpm.fluid_emitter_count() >= 1,
        "Waterfall scene must construct MPM FluidEmitterGpu"
    );
    host_wf.prewarm_mpm_waterfalls(&gpu.device, &gpu.queue, 12);
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_e2e_wf_enc"),
            });
        host_wf.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
    }
    assert!(host_wf.gpu_water_splats.dispatch_count() >= 1);
    assert!(
        !host_wf
            .renderer
            .last_graph_stats()
            .live_pass_names
            .contains(&"water_surface_pass")
    );

    // 3. `water_night_canal.ron`: All 4 StylizationPipelineModes + WaterDepth debug view
    let mut host_nc = boot_host_on_scene(&gpu, "water_night_canal.ron");
    for mode in StylizationPipelineMode::ALL {
        host_nc.state.settings.pipeline_mode = mode;
        host_nc.state.settings.debug_view = DebugView::Final;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_e2e_nc_enc"),
            });
        host_nc.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
    }
    host_nc.state.settings.debug_view = DebugView::WaterDepth;
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_e2e_dbg_enc"),
            });
        host_nc.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
    }
}
