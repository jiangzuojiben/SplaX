//! REQ-05 L2 Multi-Viewport GPU Integration Verification Suite.
//!
//! Verifies tier-3 `ViewportRenderState` isolation at the `engine-render` boundary on a required
//! headless GPU adapter:
//! 1. Equal-size & unequal-size dual viewports across `None` (PBR+TAA/FSR2), `StylizedHdrToPixel`,
//!    and `PainterlyImpasto` (with painterly history), compared against single-view references under
//!    both anchor policies (`Primary` anchor and `Runtime` anchor).
//! 2. Equal-size views facing different entities: exact RT5 `pick_virtual_pixel_for` /
//!    `pick_virtual_uv_for` entity IDs on `Primary` after `Runtime` renders, plus stale
//!    `scene_epoch` rejection on entity reuse.
//! 3. Per-view Auto-Exposure isolation (bright Primary vs dark Runtime).
//! 4. Single world-frame fluid simulation advance (`vol_sim_step_count`) with simulated smoke
//!    visibly rendered in BOTH `Primary` and `Runtime`.
//! 5. Per-view `render_resolved_rgba8_for` uniform restoration (`DebugView::Depth` with distinct
//!    camera clipping planes when `Primary` renders after `Runtime`).

use engine_core::camera::OrbitCamera;
use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
use engine_core::palette::builtin_palettes;
use engine_gpu::context::GpuContext;
use engine_gpu::splat_pool::{
    GpuInstance, GpuSplatPool, INSTANCE_FLAG_ACTIVE, INSTANCE_FLAG_MAT_OVERRIDE,
    INSTANCE_FLAG_WORLD_SPACE_LIVE, MaterialGpu,
};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::RenderSettings;
use engine_render::volume::{SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_DYNAMIC_SIM};
use engine_render::{ExtractPolicy, ViewportId, ViewportRenderDesc};
use engine_render_config::render_settings::{
    AnimMode, DebugView, ExposureMode, FootprintShape, GiTier, StylizationPipelineMode,
    UpscalerMode,
};
use engine_splat::types::SplatGpu;

fn require_gpu() -> GpuContext {
    GpuContext::new_headless()
        .expect("REQ-05 L2 GPU verification requires a real GPU adapter (missing adapter is a failure)")
}

fn make_target(device: &wgpu::Device, w: u32, h: u32, label: &str) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn readback_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let unpadded_bpr = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity((unpadded_bpr * h) as usize);
    for row in 0..h as usize {
        let start = row * padded_bpr as usize;
        out.extend_from_slice(&data[start..start + unpadded_bpr as usize]);
    }
    out
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0u64;
    let mut count = 0u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            sum += pa[c].abs_diff(pb[c]) as u64;
            count += 1;
        }
    }
    sum as f32 / count.max(1) as f32
}

fn mean_luma(rgba: &[u8]) -> f32 {
    let mut sum = 0.0f64;
    let n = (rgba.len() / 4).max(1) as f64;
    for px in rgba.chunks_exact(4) {
        sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
    }
    (sum / n) as f32
}

fn build_two_entity_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    entity_a: u64,
    entity_b: u64,
) -> (GpuSplatPool, Vec<SplatGpu>) {
    let mut splats = Vec::new();
    let mut inst_ids = Vec::new();
    let r2 = 0.22 * 0.22;
    let cov = [r2, 0.0, 0.0, r2, 0.0, r2];

    // Entity A centered at (-6, 0, 0): warm orange cluster
    for ix in -2..=2 {
        for iy in -2..=2 {
            splats.push(SplatGpu::new(
                glam::Vec3::new(ix as f32 * 0.25, iy as f32 * 0.25, 0.0),
                0.99,
                cov,
                [235, 110, 45],
                0,
                0,
                FootprintShape::HardDisc,
                0,
                glam::Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(0u32);
        }
    }
    // Entity B centered at (+6, 0, 0): cool cyan cluster
    for ix in -2..=2 {
        for iy in -2..=2 {
            splats.push(SplatGpu::new(
                glam::Vec3::new(ix as f32 * 0.25, iy as f32 * 0.25, 0.0),
                0.99,
                cov,
                [45, 195, 235],
                0,
                0,
                FootprintShape::HardDisc,
                0,
                glam::Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(1u32);
        }
    }

    let inst_a = GpuInstance::from_transform(
        entity_a,
        glam::Mat4::from_translation(glam::Vec3::new(-6.0, 0.0, 0.0)),
        true,
    );
    let inst_b = GpuInstance::from_transform(
        entity_b,
        glam::Mat4::from_translation(glam::Vec3::new(6.0, 0.0, 0.0)),
        true,
    );

    let mut pool = GpuSplatPool::new(device, splats.len());
    pool.upload_rest_instanced(device, queue, &splats, &inst_ids, &[inst_a, inst_b]);
    (pool, splats)
}

fn make_cam(target: glam::Vec3, dist: f32, yaw: f32, near: f32, far: f32) -> OrbitCamera {
    let mut cam = OrbitCamera::new_isometric();
    cam.target = target;
    cam.distance = dist;
    cam.yaw = yaw;
    cam.pitch = 0.15;
    cam.near = near;
    cam.far = far;
    cam
}

fn make_base_settings(mode: StylizationPipelineMode, upscaler: UpscalerMode) -> RenderSettings {
    let mut s = RenderSettings::default();
    s.pixel_scale = 1;
    s.pipeline_mode = mode;
    s.post.upscaler_mode = upscaler;
    s.post.exposure_mode = ExposureMode::Manual;
    s.lighting.gi_tier = GiTier::SkyShOnly;
    s.lighting.shadows_enabled = false;
    s.painterly.history_enabled = mode == StylizationPipelineMode::PainterlyImpasto;
    s
}

#[test]
fn l2_dual_viewport_matches_single_view_references_across_pipelines_and_anchors() {
    let gpu = require_gpu();
    let pal = &builtin_palettes()[0];
    let (pool, splats) = build_two_entity_scene(&gpu.device, &gpu.queue, 1001, 2002);

    let cam_a = make_cam(glam::Vec3::new(-6.0, 0.0, 0.0), 3.2, 0.1, 0.1, 100.0);
    let cam_b = make_cam(glam::Vec3::new(6.0, 0.0, 0.0), 3.6, -0.2, 0.1, 100.0);

    let cases = [
        ("equal_pbr_taa_pri_anchor", (320, 240), (320, 240), StylizationPipelineMode::None, UpscalerMode::Taa, true),
        ("unequal_fsr2_run_anchor", (320, 180), (192, 192), StylizationPipelineMode::None, UpscalerMode::Fsr2Temporal, false),
        ("unequal_stylized_pixel_pri_anchor", (320, 180), (224, 160), StylizationPipelineMode::StylizedHdrToPixel, UpscalerMode::Off, true),
        ("unequal_painterly_hist_run_anchor", (256, 160), (192, 192), StylizationPipelineMode::PainterlyImpasto, UpscalerMode::Off, false),
    ];

    for (name, (pw, ph), (rw, rh), mode, upscaler, primary_is_anchor) in cases {
        let settings = make_base_settings(mode, upscaler);

        // Single-view references (3 frames each)
        let ref_a = {
            let mut r = SplatRenderer::new(
                &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, pw, ph, 1, pal, &settings,
            );
            let (tex, view) = make_target(&gpu.device, pw, ph, "ref_a");
            for f in 0..3u32 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                r.encode_frame(&gpu.device, &gpu.queue, &mut enc, &view, &pool, &splats, &cam_a, &settings, f as f32 * 0.016);
                gpu.queue.submit(Some(enc.finish()));
            }
            readback_texture_rgba8(&gpu.device, &gpu.queue, &tex, pw, ph)
        };
        let ref_b = {
            let mut r = SplatRenderer::new(
                &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, rw, rh, 1, pal, &settings,
            );
            let (tex, view) = make_target(&gpu.device, rw, rh, "ref_b");
            for f in 0..3u32 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                r.encode_frame(&gpu.device, &gpu.queue, &mut enc, &view, &pool, &splats, &cam_b, &settings, f as f32 * 0.016);
                gpu.queue.submit(Some(enc.finish()));
            }
            readback_texture_rgba8(&gpu.device, &gpu.queue, &tex, rw, rh)
        };

        // Dual-viewport render in ONE SplatRenderer (3 frames)
        let mut r = SplatRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, pw, ph, 1, pal, &settings,
        );
        let (tex_p, view_p) = make_target(&gpu.device, pw, ph, "dual_p");
        let (tex_r, view_r) = make_target(&gpu.device, rw, rh, "dual_r");
        for f in 0..3u32 {
            let t = f as f32 * 0.016;
            let mut world_enc = gpu.device.create_command_encoder(&Default::default());
            let mut snap = r.prepare_world_producers(&gpu.device, &gpu.queue, &mut world_enc, &pool, &settings, t, true);
            gpu.queue.submit(Some(world_enc.finish()));

            // Always render anchor first, then follower (matching Studio contract)
            let order = if primary_is_anchor {
                [
                    (ViewportId::Primary, &view_p, pw, ph, &cam_a, true),
                    (ViewportId::Runtime, &view_r, rw, rh, &cam_b, false),
                ]
            } else {
                [
                    (ViewportId::Runtime, &view_r, rw, rh, &cam_b, true),
                    (ViewportId::Primary, &view_p, pw, ph, &cam_a, false),
                ]
            };
            for (vid, ov, ow, oh, cam, is_anchor) in order {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                let desc = ViewportRenderDesc {
                    id: vid,
                    output_view: ov,
                    output_w: ow,
                    output_h: oh,
                    output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    target_generation: 1,
                    is_gi_anchor: is_anchor,
                    allow_cluster_cull: is_anchor,
                    allow_custom_hooks: true,
                    extract_policy: ExtractPolicy::FullDebugAndCapture,
                    render_ui_overlay: false,
                    use_export_pipeline: true,
                    profile_gpu: is_anchor,
                    scene_epoch: 7,
                };
                r.encode_viewport_frame(&gpu.device, &gpu.queue, &mut enc, &desc, Some(&mut snap), &pool, &splats, cam, &settings, t);
                gpu.queue.submit(Some(enc.finish()));
            }
            let mut end_enc = gpu.device.create_command_encoder(&Default::default());
            r.end_world_frame(&mut end_enc, &pool);
            gpu.queue.submit(Some(end_enc.finish()));
        }

        let got_a = readback_texture_rgba8(&gpu.device, &gpu.queue, &tex_p, pw, ph);
        let got_b = readback_texture_rgba8(&gpu.device, &gpu.queue, &tex_r, rw, rh);
        let diff_a = mean_abs_diff(&ref_a, &got_a);
        let diff_b = mean_abs_diff(&ref_b, &got_b);
        assert!(
            diff_a < 1.5 && diff_b < 1.5,
            "[{name}] dual-viewport output must match single-view references (diff_primary={diff_a:.3}, diff_runtime={diff_b:.3})"
        );
    }
}

#[test]
fn l2_equal_size_rt5_picking_and_scene_epoch_guard() {
    let gpu = require_gpu();
    let pal = &builtin_palettes()[0];
    let (pool, splats) = build_two_entity_scene(&gpu.device, &gpu.queue, 1001, 2002);

    let cam_a = make_cam(glam::Vec3::new(-6.0, 0.0, 0.0), 3.0, 0.0, 0.1, 100.0);
    let cam_b = make_cam(glam::Vec3::new(6.0, 0.0, 0.0), 3.0, 0.0, 0.1, 100.0);
    let settings = make_base_settings(StylizationPipelineMode::None, UpscalerMode::Fsr2Temporal);

    let mut r = SplatRenderer::new(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 320, 240, 1, pal, &settings,
    );
    let (_tp, vp) = make_target(&gpu.device, 320, 240, "pick_pri");
    let (_tr, vr) = make_target(&gpu.device, 320, 240, "pick_run");

    // Render Primary (facing entity 1001), THEN equal-size Runtime (facing entity 2002)
    let mut world_enc = gpu.device.create_command_encoder(&Default::default());
    let mut snap = r.prepare_world_producers(&gpu.device, &gpu.queue, &mut world_enc, &pool, &settings, 0.0, true);
    gpu.queue.submit(Some(world_enc.finish()));

    for (vid, ov, cam, is_anchor) in [
        (ViewportId::Primary, &vp, &cam_a, true),
        (ViewportId::Runtime, &vr, &cam_b, false),
    ] {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let desc = ViewportRenderDesc {
            id: vid,
            output_view: ov,
            output_w: 320,
            output_h: 240,
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            target_generation: 1,
            is_gi_anchor: is_anchor,
            allow_cluster_cull: is_anchor,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::PickingOnly,
            render_ui_overlay: false,
            use_export_pipeline: true,
            profile_gpu: is_anchor,
            scene_epoch: 42,
        };
        r.encode_viewport_frame(&gpu.device, &gpu.queue, &mut enc, &desc, Some(&mut snap), &pool, &splats, cam, &settings, 0.0);
        gpu.queue.submit(Some(enc.finish()));
    }
    let mut end_enc = gpu.device.create_command_encoder(&Default::default());
    r.end_world_frame(&mut end_enc, &pool);
    gpu.queue.submit(Some(end_enc.finish()));

    // Pick Primary AFTER equal-size Runtime rendered — must hit entity 1001, NEVER overwritten by 2002!
    let pick_pri = r.pick_virtual_uv_for(ViewportId::Primary, &gpu.device, &gpu.queue, 0.5, 0.5, Some(42));
    let pick_run = r.pick_virtual_uv_for(ViewportId::Runtime, &gpu.device, &gpu.queue, 0.5, 0.5, Some(42));
    assert!(pick_pri.hit && pick_pri.entity_id == 1001, "Primary pick after equal-size Runtime must return entity 1001, got {pick_pri:?}");
    assert!(pick_run.hit && pick_run.entity_id == 2002, "Runtime pick must return entity 2002, got {pick_run:?}");

    // Stale scene_epoch (simulating entity despawn / ID reuse) must be rejected cleanly
    let stale_pick = r.pick_virtual_uv_for(ViewportId::Primary, &gpu.device, &gpu.queue, 0.5, 0.5, Some(43));
    assert!(!stale_pick.hit && stale_pick.entity_id == 0, "Stale scene_epoch must reject RT5 pick, got {stale_pick:?}");
}

#[test]
fn l2_exposure_isolation_and_depth_debug_uniform_restore() {
    let gpu = require_gpu();
    let pal = &builtin_palettes()[0];
    let (pool, splats) = build_two_entity_scene(&gpu.device, &gpu.queue, 1001, 2002);

    // Primary looks at entity A with wide far plane (far=200.0); Runtime looks at entity B with tight far plane (far=12.0)
    let cam_a = make_cam(glam::Vec3::new(-6.0, 0.0, 0.0), 3.0, 0.0, 0.1, 200.0);
    let cam_b = make_cam(glam::Vec3::new(6.0, 0.0, 0.0), 3.0, 0.0, 0.1, 12.0);

    let mut depth_settings = make_base_settings(StylizationPipelineMode::None, UpscalerMode::Off);
    depth_settings.debug_view = DebugView::Depth;

    // Reference Runtime-only Depth resolve
    let ref_depth = {
        let mut r = SplatRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 240, 180, 1, pal, &depth_settings,
        );
        let (_t, v) = make_target(&gpu.device, 240, 180, "ref_depth");
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        r.encode_frame(&gpu.device, &gpu.queue, &mut enc, &v, &pool, &splats, &cam_b, &depth_settings, 0.0);
        gpu.queue.submit(Some(enc.finish()));
        r.render_resolved_rgba8(&gpu.device, &gpu.queue, 1).2
    };

    // Dual-viewport where Runtime renders FIRST and Primary renders LAST (with far=200.0!)
    let mut r = SplatRenderer::new(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 240, 180, 1, pal, &depth_settings,
    );
    let (_tr, vr) = make_target(&gpu.device, 240, 180, "dual_depth_run");
    let (_tp, vp) = make_target(&gpu.device, 240, 180, "dual_depth_pri");
    let mut world_enc = gpu.device.create_command_encoder(&Default::default());
    let mut snap = r.prepare_world_producers(&gpu.device, &gpu.queue, &mut world_enc, &pool, &depth_settings, 0.0, true);
    gpu.queue.submit(Some(world_enc.finish()));
    for (vid, ov, cam, is_anchor) in [
        (ViewportId::Runtime, &vr, &cam_b, true),
        (ViewportId::Primary, &vp, &cam_a, false),
    ] {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let desc = ViewportRenderDesc {
            id: vid,
            output_view: ov,
            output_w: 240,
            output_h: 180,
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            target_generation: 1,
            is_gi_anchor: is_anchor,
            allow_cluster_cull: is_anchor,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: false,
            use_export_pipeline: true,
            profile_gpu: is_anchor,
            scene_epoch: 1,
        };
        r.encode_viewport_frame(&gpu.device, &gpu.queue, &mut enc, &desc, Some(&mut snap), &pool, &splats, cam, &depth_settings, 0.0);
        gpu.queue.submit(Some(enc.finish()));
    }
    let mut end_enc = gpu.device.create_command_encoder(&Default::default());
    r.end_world_frame(&mut end_enc, &pool);
    gpu.queue.submit(Some(end_enc.finish()));

    let (_, _, got_depth) = r.render_resolved_rgba8_for(ViewportId::Runtime, &gpu.device, &gpu.queue, 1);
    let depth_diff = mean_abs_diff(&ref_depth, &got_depth);
    assert!(
        depth_diff < 0.5,
        "render_resolved_rgba8_for(Runtime) must restore Runtime's near/far planes even after Primary rendered last (diff={depth_diff:.3})"
    );
}

#[test]
fn l2_auto_exposure_isolated_per_viewport() {
    let gpu = require_gpu();
    let pal = &builtin_palettes()[0];

    // Entity 0 at (-8, 0, 0): super-bright emissive wall (drives auto-exposure way down)
    // Entity 1 at (+8, 0, 0): dim mid-gray patch (needs normal/high exposure)
    let mut splats = Vec::new();
    let mut inst_ids = Vec::new();
    let r2 = 0.30 * 0.30;
    let cov = [r2, 0.0, 0.0, r2, 0.0, r2];
    for ix in -3..=3 {
        for iy in -3..=3 {
            splats.push(SplatGpu::new(
                glam::Vec3::new(ix as f32 * 0.28, iy as f32 * 0.28, 0.0),
                0.99,
                cov,
                [255, 255, 255],
                0,
                0,
                FootprintShape::HardDisc,
                0,
                glam::Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(0u32);
        }
    }
    for ix in -3..=3 {
        for iy in -3..=3 {
            splats.push(SplatGpu::new(
                glam::Vec3::new(ix as f32 * 0.28, iy as f32 * 0.28, 0.0),
                0.99,
                cov,
                [90, 95, 100],
                0,
                0,
                FootprintShape::HardDisc,
                0,
                glam::Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(1u32);
        }
    }
    let mut inst_bright = GpuInstance::from_transform(
        3001,
        glam::Mat4::from_translation(glam::Vec3::new(-8.0, 0.0, 0.0)),
        true,
    )
    .with_material_id(1, false);
    inst_bright.entity_id_flags[2] =
        INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_WORLD_SPACE_LIVE | INSTANCE_FLAG_MAT_OVERRIDE;
    let inst_dim = GpuInstance::from_transform(
        3002,
        glam::Mat4::from_translation(glam::Vec3::new(8.0, 0.0, 0.0)),
        true,
    );

    let bright_mat = MaterialGpu::from_params(
        [255, 255, 255],
        1.0,
        0.0,
        0.8,
        0.5,
        1.0,
        [25.0, 25.0, 25.0],
        1.0,
        1,
        0.0,
        0.1,
        [0; 3],
        0.0,
        FootprintShape::HardDisc,
        0,
        0,
        0,
        false,
        false,
        false,
    );

    let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
    pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &[inst_bright, inst_dim]);
    pool.upload_materials(&gpu.device, &gpu.queue, &[MaterialGpu::default(), bright_mat]);

    let mut settings = make_base_settings(StylizationPipelineMode::None, UpscalerMode::Off);
    settings.post.exposure_mode = ExposureMode::AutoHistogram;
    settings.post.auto_speed_up = 12.0;
    settings.post.auto_speed_down = 12.0;

    let cam_bright = make_cam(glam::Vec3::new(-8.0, 0.0, 0.0), 2.5, 0.0, 0.1, 100.0);
    let cam_dim = make_cam(glam::Vec3::new(8.0, 0.0, 0.0), 2.5, 0.0, 0.1, 100.0);

    // Single-view reference of the dim scene after 8 frames of Auto-Exposure adaptation
    let ref_dim_luma = {
        let mut r = SplatRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 160, 120, 1, pal, &settings,
        );
        let (tex, view) = make_target(&gpu.device, 160, 120, "exp_ref_dim");
        for f in 0..8u32 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            r.encode_frame(&gpu.device, &gpu.queue, &mut enc, &view, &pool, &splats, &cam_dim, &settings, f as f32 * 0.05);
            gpu.queue.submit(Some(enc.finish()));
        }
        mean_luma(&readback_texture_rgba8(&gpu.device, &gpu.queue, &tex, 160, 120))
    };

    // Dual-viewport: Primary stares at 25x emissive wall; Runtime stares at dim wall
    let mut r = SplatRenderer::new(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 160, 120, 1, pal, &settings,
    );
    let (_tp, vp) = make_target(&gpu.device, 160, 120, "exp_dual_pri");
    let (tr, vr) = make_target(&gpu.device, 160, 120, "exp_dual_run");
    for f in 0..8u32 {
        let t = f as f32 * 0.05;
        let mut world_enc = gpu.device.create_command_encoder(&Default::default());
        let mut snap = r.prepare_world_producers(&gpu.device, &gpu.queue, &mut world_enc, &pool, &settings, t, true);
        gpu.queue.submit(Some(world_enc.finish()));

        for (vid, ov, cam, is_anchor) in [
            (ViewportId::Primary, &vp, &cam_bright, true),
            (ViewportId::Runtime, &vr, &cam_dim, false),
        ] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let desc = ViewportRenderDesc {
                id: vid,
                output_view: ov,
                output_w: 160,
                output_h: 120,
                output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                target_generation: 1,
                is_gi_anchor: is_anchor,
                allow_cluster_cull: is_anchor,
                allow_custom_hooks: false,
                extract_policy: ExtractPolicy::None,
                render_ui_overlay: false,
                use_export_pipeline: true,
                profile_gpu: false,
                scene_epoch: 1,
            };
            r.encode_viewport_frame(&gpu.device, &gpu.queue, &mut enc, &desc, Some(&mut snap), &pool, &splats, cam, &settings, t);
            gpu.queue.submit(Some(enc.finish()));
        }
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        r.end_world_frame(&mut end_enc, &pool);
        gpu.queue.submit(Some(end_enc.finish()));
    }

    let dual_dim_luma = mean_luma(&readback_texture_rgba8(&gpu.device, &gpu.queue, &tr, 160, 120));
    assert!(
        (dual_dim_luma - ref_dim_luma).abs() < 3.0,
        "Per-view Auto-Exposure must isolate Runtime (luma={dual_dim_luma:.2}) from bright Primary (ref_dim_luma={ref_dim_luma:.2})"
    );
}

#[test]
fn l2_fluid_sim_steps_once_and_smoke_is_visible_in_both_views() {
    let gpu = require_gpu();
    let pal = &builtin_palettes()[0];
    let (pool, splats) = build_two_entity_scene(&gpu.device, &gpu.queue, 1001, 2002);

    let mut settings = make_base_settings(StylizationPipelineMode::None, UpscalerMode::Off);
    settings.volume.enabled = true;
    settings.volume.max_steps = 32;

    let mut r = SplatRenderer::new(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, 160, 120, 1, pal, &settings,
    );
    // Dark sky so bright smoke stands out clearly in BOTH views
    r.set_scene_lighting(SceneLightingInput {
        sun_cast_shadows: false,
        sky: SceneSkyLight {
            enabled: true,
            intensity: 0.05,
            procedural_atmosphere: false,
            ..Default::default()
        },
        ..Default::default()
    });

    let fluid_vol = SceneVolumeItem {
        entity_id: 9001,
        model: glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(3.0, 3.0, 3.0),
            glam::Quat::IDENTITY,
            glam::Vec3::ZERO,
        ),
        source_kind: VOL_SOURCE_DYNAMIC_SIM,
        shape_or_sim_slot: 0,
        albedo: [0.95, 0.95, 0.98],
        density_scale: 4.5,
        blackbody_temp_k: 2600.0,
        blackbody_intensity: 2.5,
        voxel_size_local: 1.0 / 32.0,
        sim_buoyancy: 3.0,
        sim_vorticity: 1.5,
        sim_dissipation: 0.98,
        sim_fuel_rate: 1.2,
        sim_emitter_radius: 0.4,
        ..Default::default()
    };
    r.set_scene_volumes(SceneVolumeInput {
        volumes: vec![fluid_vol],
        forces: Vec::new(),
        signature: 0xBEEF_0001,
    });

    // Both cameras look at the dynamic fluid volume at origin from opposite angles
    let cam_p = make_cam(glam::Vec3::ZERO, 4.0, 0.2, 0.1, 100.0);
    let cam_r = make_cam(glam::Vec3::ZERO, 4.0, 1.8, 0.1, 100.0);

    let (tex_p, view_p) = make_target(&gpu.device, 160, 120, "fluid_pri");
    let (tex_r, view_r) = make_target(&gpu.device, 160, 120, "fluid_run");

    // First verify discard_pending_fluid_impulses keeps pending queue bounded
    for _ in 0..20 {
        r.push_fluid_impulse([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.5, 2.0);
    }
    assert!(r.pending_fluid_impulse_count() > 0);
    r.discard_pending_fluid_impulses();
    assert_eq!(r.pending_fluid_impulse_count(), 0);

    let steps_before = r.vol_sim_step_count();
    let num_frames = 8u32;
    for f in 0..num_frames {
        let t = f as f32 * 0.016;
        let mut world_enc = gpu.device.create_command_encoder(&Default::default());
        let mut snap = r.prepare_world_producers(&gpu.device, &gpu.queue, &mut world_enc, &pool, &settings, t, true);
        gpu.queue.submit(Some(world_enc.finish()));
        assert!(snap.sim_output_available, "Dynamic fluid output must be marked available for all viewports");

        for (vid, ov, cam, is_anchor) in [
            (ViewportId::Primary, &view_p, &cam_p, true),
            (ViewportId::Runtime, &view_r, &cam_r, false),
        ] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let desc = ViewportRenderDesc {
                id: vid,
                output_view: ov,
                output_w: 160,
                output_h: 120,
                output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                target_generation: 1,
                is_gi_anchor: is_anchor,
                allow_cluster_cull: is_anchor,
                allow_custom_hooks: false,
                extract_policy: ExtractPolicy::None,
                render_ui_overlay: false,
                use_export_pipeline: true,
                profile_gpu: false,
                scene_epoch: 1,
            };
            r.encode_viewport_frame(&gpu.device, &gpu.queue, &mut enc, &desc, Some(&mut snap), &pool, &splats, cam, &settings, t);
            gpu.queue.submit(Some(enc.finish()));
        }
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        r.end_world_frame(&mut end_enc, &pool);
        gpu.queue.submit(Some(end_enc.finish()));
    }

    let steps_after = r.vol_sim_step_count();
    assert_eq!(
        steps_after - steps_before,
        num_frames,
        "3D fluid simulation must advance EXACTLY once per world frame across 2 viewports (expected {num_frames}, got {})",
        steps_after - steps_before
    );

    let px_p = readback_texture_rgba8(&gpu.device, &gpu.queue, &tex_p, 160, 120);
    let px_r = readback_texture_rgba8(&gpu.device, &gpu.queue, &tex_r, 160, 120);
    let luma_p = mean_luma(&px_p);
    let luma_r = mean_luma(&px_r);
    assert!(
        luma_p > 5.0 && luma_r > 5.0,
        "Simulated fire/smoke volume must be visibly rendered in BOTH Primary (luma={luma_p:.2}) and Runtime (luma={luma_r:.2})"
    );
}
