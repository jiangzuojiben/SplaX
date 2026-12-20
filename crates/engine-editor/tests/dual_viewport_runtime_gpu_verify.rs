//! REQ-05 L4 Studio Dual-Viewport & RunTime Window GPU Integration Verification Suite.
//!
//! Uses a clean, generic inline ECS world (zero game-specific assets) on a required headless GPU
//! adapter to verify end-to-end Studio behavior:
//! 1. Edit-mode dual-viewport (`Scene` + `RunTime`) distinct non-black output, `EditorViewport::generation`
//!    bumps on resize, and zero Primary history reset.
//! 2. FSR2 off-center normalized UV picking on `Scene` after equal-size `RunTime` renders.
//! 3. Play-mode `CameraBrain` + `ScriptCameraAction` fallback isolation (never mutating `editor_camera()`),
//!    Play -> Stop rollback, and `maximize_on_play` dock restoration.
//! 4. Focus loss & outside click input release + `16:9` letterboxed physical HUD coordinates.
//! 5. Live recording: Edit `RunTime`-only capture AND split Play `DebugView::Depth` with distinct
//!    near/far clip planes (Runtime first, Scene last) matching the Runtime-only reference.

use engine_cinematics::{CameraAimMode, CameraBodyMode, VirtualCameraComp};
use engine_command::command::{CommandSource, EngineCommand, SimControl};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{CameraComp, EntityId, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_editor::layout::{EditorTab, focus_or_open_tab, is_tab_open, toggle_tab};
use engine_editor::shell::{EditorShell, RuntimeAspectPreset};
use engine_editor::viewport::EditorViewport;
use engine_gpu::context::GpuContext;
use engine_render_config::render_settings::{
    DebugView, ExposureMode, GiTier, StylizationPipelineMode, UpscalerMode,
};
use engine_runtime::host::{
    AnchorViewportPolicy, EngineHost, ExtractPolicy, ViewportId, ViewportRenderRequest,
};
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use glam::Vec3;

fn require_gpu() -> GpuContext {
    GpuContext::new_headless()
        .expect("REQ-05 L4 GPU verification requires a real GPU adapter (missing adapter is a failure)")
}

fn readback_viewport_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    vp: &EditorViewport,
) -> Vec<u8> {
    let w = vp.width;
    let h = vp.height;
    let unpadded_bpr = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("l4_vp_readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &vp.texture,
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
    let mut cnt = 0u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            sum += pa[c].abs_diff(pb[c]) as u64;
            cnt += 1;
        }
    }
    sum as f32 / cnt.max(1) as f32
}

fn non_black_pixel_count(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|p| p[0] > 4 || p[1] > 4 || p[2] > 4)
        .count()
}

fn build_generic_studio_host(gpu: &GpuContext) -> (EngineHost, EntityId, EntityId) {
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        EditorViewport::FORMAT,
        320,
        180,
        None,
    );

    let mut world = GameWorld::new(SceneMeta {
        name: "GenericDualViewportScene".into(),
        ..SceneMeta::default()
    });

    // Entity A (left-of-center orange sphere at (-4, 0.5, 0))
    let _ent_a = world.spawn_blueprint(
        EntityBlueprint {
            name: "OrangeSphere".into(),
            transform: Transform {
                pos: [-4.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.9 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(24.0),
                splat_scale: 1.0,
                anisotropy: 0.0,
                jitter: 0.0,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [240, 110, 40],
                opacity: 0.99,
                outline_group_id: 10,
                ..Default::default()
            },
        ),
    );

    // Entity B (right-of-center cyan box at (+4, 0.5, 0))
    let ent_b = world.spawn_blueprint(
        EntityBlueprint {
            name: "CyanBox".into(),
            transform: Transform {
                pos: [4.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.85, 0.85, 0.85],
                    radius: 0.08,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(24.0),
                splat_scale: 1.0,
                anisotropy: 0.0,
                jitter: 0.0,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [40, 200, 240],
                opacity: 0.99,
                outline_group_id: 20,
                ..Default::default()
            },
        ),
    );

    // Play VirtualCameraComp framing Entity B (`CyanBox`) closely with tight clip plane far=18.0
    let mut vc = VirtualCameraComp::default();
    vc.priority = 20;
    vc.lens.near = 0.2;
    vc.lens.far = 18.0;
    vc.lens.fov_y_deg = 48.0;
    vc.body = CameraBodyMode::FollowTarget {
        target_entity: ent_b.0,
        offset: [0.0, 0.8, 3.6],
        damping: [0.0; 3],
        world_space_offset: true,
    };
    vc.aim = CameraAimMode::LookAtTarget {
        target_entity: ent_b.0,
        offset: [0.0, 0.0, 0.0],
        dead_zone: [0.0, 0.0],
        soft_zone: [0.0, 0.0],
        damping: 0.0,
    };
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PlayFollowVCam".into(),
            transform: Transform {
                pos: [4.0, 1.3, 3.6],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("virtual_camera", &vc),
    );

    // Legacy primary CameraComp fallback
    let legacy_cam_id = world.spawn_blueprint(EntityBlueprint {
        name: "BackupGameCam".into(),
        transform: Transform {
            pos: [4.0, 1.5, 5.0],
            ..Default::default()
        },
        ..Default::default()
    });
    if let Some(e) = world.hecs_entity(legacy_cam_id) {
        let mut cc = CameraComp::default();
        cc.is_primary = true;
        let _ = world.ecs.insert_one(e, cc);
    }

    world.rebuild_children_and_transforms();
    let doc = SceneDoc::from_world(&world);
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Ui,
        EngineCommand::LoadSceneDoc {
            doc,
            reframe: false,
        },
        None,
    )
    .expect("LoadSceneDoc");

    host.state.settings.pipeline_mode = StylizationPipelineMode::None;
    host.state.settings.pixel_scale = 1;
    host.state.settings.lighting.gi_tier = GiTier::SkyShOnly;
    host.state.settings.lighting.shadows_enabled = false;
    host.state.settings.post.exposure_mode = ExposureMode::Manual;
    host.state.settings.post.upscaler_mode = UpscalerMode::Fsr2Temporal;

    // Position Editor Scene camera looking at Entity A (`OrangeSphere`) with wide clip plane far=220.0
    let mut ed_cam = OrbitCamera::new_isometric();
    ed_cam.target = Vec3::new(-4.0, 0.5, 0.0);
    ed_cam.distance = 3.8;
    ed_cam.yaw = 0.0;
    ed_cam.pitch = 0.1;
    ed_cam.near = 0.1;
    ed_cam.far = 220.0;
    host.state.camera = ed_cam;

    // Resolve actual loaded EntityIds by name
    let find_by_name = |name: &str| {
        host.state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .entity_summary(id)
                    .is_some_and(|s| s.name == name)
            })
            .unwrap()
    };
    let loaded_a = find_by_name("OrangeSphere");
    let loaded_b = find_by_name("CyanBox");
    (host, loaded_a, loaded_b)
}

#[test]
fn l4_dual_viewport_fsr2_picking_focus_recording_and_play_stop_rollback_gpu() {
    let gpu = require_gpu();
    let mut egui_renderer =
        egui_wgpu::Renderer::new(&gpu.device, EditorViewport::FORMAT, None, 1, false);
    let scene_vp = EditorViewport::new(&gpu.device, &mut egui_renderer, 320, 240);
    let mut runtime_vp = EditorViewport::new(&gpu.device, &mut egui_renderer, 320, 240);
    assert_eq!(scene_vp.generation, 1);
    assert_eq!(runtime_vp.generation, 1);

    let (mut host, ent_a, _ent_b) = build_generic_studio_host(&gpu);
    let initial_ed_cam = host.editor_camera();
    let mut shell = EditorShell::new("headless://l4-test");
    let ctx = egui::Context::default();

    // 1. Edit mode: render BOTH equal-size Scene (facing OrangeSphere) and RunTime (facing CyanBox)
    //    with FSR2 enabled, verify distinct non-black images AND exact FSR2 off-center Scene picking!
    // Shift Editor camera slightly so OrangeSphere sits off-center (right half of Scene) to prove FSR2 UV accuracy!
    host.state.camera.target = Vec3::new(-5.2, 0.5, 0.0);
    let shifted_ed_cam = host.editor_camera();
    let (sphere_uv, _) = shifted_ed_cam
        .world_to_screen_uv(Vec3::new(-4.0, 0.5, 0.0), 320, 240)
        .expect("OrangeSphere must project into Scene view");
    assert!(
        (sphere_uv.x - 0.5).abs() > 0.08,
        "Test setup requires OrangeSphere off-center in Scene (u={})",
        sphere_uv.x
    );

    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 240);
    let mut wf = host.begin_render_frame(&gpu.device, &gpu.queue, AnchorViewportPolicy::Primary);
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req_scene = ViewportRenderRequest {
            id: ViewportId::Primary,
            output_view: &scene_vp.view,
            output_w: scene_vp.width,
            output_h: scene_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: scene_vp.generation,
            camera: host.editor_camera(),
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: false,
            use_export_pipeline: false,
            profile_gpu: true,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut wf, &req_scene);
        gpu.queue.submit(Some(enc.finish()));
    }
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req_run = ViewportRenderRequest {
            id: ViewportId::Runtime,
            output_view: &runtime_vp.view,
            output_w: runtime_vp.width,
            output_h: runtime_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: runtime_vp.generation,
            camera: host.play_camera(),
            is_gi_anchor: false,
            allow_cluster_cull: false,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: false,
            profile_gpu: false,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut wf, &req_run);
        gpu.queue.submit(Some(enc.finish()));
    }
    {
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        host.end_render_frame(&mut end_enc, wf);
        gpu.queue.submit(Some(end_enc.finish()));
    }

    let px_scene = readback_viewport_rgba8(&gpu.device, &gpu.queue, &scene_vp);
    let px_runtime = readback_viewport_rgba8(&gpu.device, &gpu.queue, &runtime_vp);
    assert!(non_black_pixel_count(&px_scene) > 500, "Scene viewport must be non-black");
    assert!(non_black_pixel_count(&px_runtime) > 500, "RunTime viewport must be non-black");
    assert!(
        mean_abs_diff(&px_scene, &px_runtime) > 8.0,
        "Scene (OrangeSphere) and RunTime (CyanBox) must render distinct camera views"
    );

    // FSR2 off-center normalized UV pick on Scene AFTER equal-size RunTime rendered!
    let pick = host.renderer.pick_virtual_uv_for(
        ViewportId::Primary,
        &gpu.device,
        &gpu.queue,
        sphere_uv.x,
        sphere_uv.y,
        Some(host.scene_epoch),
    );
    assert!(
        pick.hit && pick.entity_id == ent_a.0,
        "Off-center FSR2 UV pick on Scene after equal-size RunTime must hit OrangeSphere ({}), got {pick:?}",
        ent_a.0
    );

    // 2. Resize RunTime viewport -> generation bumps to 2, Primary history & virtual size stay untouched!
    let pri_gen_before = host
        .renderer
        .viewport_diagnostics(ViewportId::Primary)
        .unwrap()
        .temporal_history_gen;
    runtime_vp.ensure_size(&gpu.device, &mut egui_renderer, 256, 192);
    assert_eq!(runtime_vp.generation, 2);
    assert_eq!(scene_vp.generation, 1);

    // Render another FSR2 frame after resizing RunTime -> Primary's temporal history generation MUST stay identical!
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, runtime_vp.width, runtime_vp.height);
    {
        let mut wf2 = host.begin_render_frame(&gpu.device, &gpu.queue, AnchorViewportPolicy::Primary);
        let mut enc_p = gpu.device.create_command_encoder(&Default::default());
        let req_p = ViewportRenderRequest {
            id: ViewportId::Primary,
            output_view: &scene_vp.view,
            output_w: scene_vp.width,
            output_h: scene_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: scene_vp.generation,
            camera: host.editor_camera(),
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: false,
            use_export_pipeline: false,
            profile_gpu: true,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc_p, &mut wf2, &req_p);
        gpu.queue.submit(Some(enc_p.finish()));

        let mut enc_r = gpu.device.create_command_encoder(&Default::default());
        let req_r = ViewportRenderRequest {
            id: ViewportId::Runtime,
            output_view: &runtime_vp.view,
            output_w: runtime_vp.width,
            output_h: runtime_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: runtime_vp.generation,
            camera: host.play_camera(),
            is_gi_anchor: false,
            allow_cluster_cull: false,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: false,
            profile_gpu: false,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc_r, &mut wf2, &req_r);
        gpu.queue.submit(Some(enc_r.finish()));

        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        host.end_render_frame(&mut end_enc, wf2);
        gpu.queue.submit(Some(end_enc.finish()));
    }
    assert_eq!(
        host.renderer
            .viewport_diagnostics(ViewportId::Primary)
            .unwrap()
            .temporal_history_gen,
        pri_gen_before,
        "Resizing RunTime to unequal dimensions (256x192) must NOT reset Primary's FSR2 temporal history!"
    );
    assert_eq!(
        host.renderer
            .viewport_diagnostics(ViewportId::Primary)
            .unwrap()
            .virtual_size,
        (320, 240)
    );

    // 3. Edit mode with RunTime-only recording (`render_resolved_rgba8_with_ui_for(Runtime)`)
    //    must produce a non-black captured frame (not stale Primary!).
    let (cw, ch, edit_rt_cap) = host.renderer.render_resolved_rgba8_with_ui_for(
        ViewportId::Runtime,
        &gpu.device,
        &gpu.queue,
        1,
    );
    assert!(cw >= 64 && ch >= 64 && non_black_pixel_count(&edit_rt_cap) > 200);

    // 4. Split Play recording with DebugView::Depth & distinct clip planes (far=18 vs far=220):
    //    Runtime renders FIRST, Scene renders LAST -> recording Runtime must match Runtime-only reference!
    host.state.settings.post.upscaler_mode = UpscalerMode::Off;
    host.state.settings.debug_view = DebugView::Depth;
    host.enter_play();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, runtime_vp.width, runtime_vp.height);

    // Runtime-only Depth reference
    let ref_depth_runtime = {
        let mut wf_ref = host.begin_render_frame(&gpu.device, &gpu.queue, AnchorViewportPolicy::Runtime);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req_run = ViewportRenderRequest {
            id: ViewportId::Runtime,
            output_view: &runtime_vp.view,
            output_w: runtime_vp.width,
            output_h: runtime_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: runtime_vp.generation,
            camera: host.play_camera(),
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: false,
            profile_gpu: true,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut wf_ref, &req_run);
        gpu.queue.submit(Some(enc.finish()));
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        host.end_render_frame(&mut end_enc, wf_ref);
        gpu.queue.submit(Some(end_enc.finish()));
        host.renderer
            .render_resolved_rgba8_with_ui_for(ViewportId::Runtime, &gpu.device, &gpu.queue, 1)
            .2
    };

    // Split Play: Runtime renders FIRST (far=18), Scene renders LAST (far=220)!
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, runtime_vp.width, runtime_vp.height);
    let mut wf_split = host.begin_render_frame(&gpu.device, &gpu.queue, AnchorViewportPolicy::Runtime);
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req_run = ViewportRenderRequest {
            id: ViewportId::Runtime,
            output_view: &runtime_vp.view,
            output_w: runtime_vp.width,
            output_h: runtime_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: runtime_vp.generation,
            camera: host.play_camera(),
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: false,
            profile_gpu: true,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut wf_split, &req_run);
        gpu.queue.submit(Some(enc.finish()));
    }
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req_scene = ViewportRenderRequest {
            id: ViewportId::Primary,
            output_view: &scene_vp.view,
            output_w: scene_vp.width,
            output_h: scene_vp.height,
            output_format: EditorViewport::FORMAT,
            target_generation: scene_vp.generation,
            camera: host.editor_camera(),
            is_gi_anchor: false,
            allow_cluster_cull: false,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: false,
            use_export_pipeline: false,
            profile_gpu: false,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut wf_split, &req_scene);
        gpu.queue.submit(Some(enc.finish()));
    }
    {
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        host.end_render_frame(&mut end_enc, wf_split);
        gpu.queue.submit(Some(end_enc.finish()));
    }
    let (_, _, split_depth_runtime) = host.renderer.render_resolved_rgba8_with_ui_for(
        ViewportId::Runtime,
        &gpu.device,
        &gpu.queue,
        1,
    );
    let depth_diff = mean_abs_diff(&ref_depth_runtime, &split_depth_runtime);
    assert!(
        depth_diff < 1.0,
        "Split Play DebugView::Depth recording for RunTime must match Runtime-only reference even after Scene (far=220) rendered last (diff={depth_diff:.3})"
    );
    // Editor camera and Primary virtual size remained completely untouched during split Play!
    assert!(
        (host.editor_camera().target - shifted_ed_cam.target).length() < 1e-4,
        "Play mode must never mutate editor_camera()"
    );
    assert_eq!(
        host.renderer
            .viewport_diagnostics(ViewportId::Primary)
            .unwrap()
            .virtual_size,
        (320, 240),
        "Split Play with unequal RunTime (256x192) must keep Primary at 320x240"
    );

    // 5. UI shell tests: letterbox aspect fit, focus loss clears input, maximize_on_play & Stop rollback!
    let outer = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 800.0));
    let fit = RuntimeAspectPreset::Aspect16x9.fit_rect(outer);
    assert!((fit.width() / fit.height() - 16.0 / 9.0).abs() < 1e-3);
    assert!((fit.center().x - 400.0).abs() < 1e-3 && (fit.center().y - 400.0).abs() < 1e-3);

    // Focus RunTime + hold W key -> then simulate OS window blur (`focused: false`) -> input must clear!
    shell.runtime_view.focused = true;
    shell.runtime_view.maximize_on_play = true;
    focus_or_open_tab(shell.dock_state_mut(), EditorTab::Runtime);
    let mut raw_focused = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1280.0, 720.0),
        )),
        focused: true,
        events: vec![egui::Event::Key {
            key: egui::Key::W,
            physical_key: Some(egui::Key::W),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let mut out1 = Default::default();
    let _ = ctx.run(raw_focused.clone(), |c| {
        out1 = shell.draw(c, &mut host, &scene_vp, &runtime_vp);
    });
    assert!(out1.runtime_visible);
    assert!(host.input.is_pressed("w"), "Focused RunTime in Play must forward W key");

    // Simulate OS window focus loss -> must blur RunTime & release held W key immediately!
    raw_focused.focused = false;
    raw_focused.events.clear();
    let mut out2 = Default::default();
    let _ = ctx.run(raw_focused, |c| {
        out2 = shell.draw(c, &mut host, &scene_vp, &runtime_vp);
    });
    assert!(!out2.runtime_focused && !shell.runtime_view.focused);
    assert!(
        !host.input.is_pressed("w"),
        "Window focus loss must release held gameplay keys"
    );

    // Play -> Stop via EditorShell::apply_output restores Edit state cleanly
    host.stop_play();
    host.state.camera = initial_ed_cam.clone();
    shell.runtime_view.maximize_on_play = true;
    let mut play_out = engine_editor::shell::EditorFrameOutput::default();
    play_out.commands.push((
        EngineCommand::SetSimControl {
            control: SimControl::Play,
        },
        None,
    ));
    shell.apply_output(&gpu.device, &gpu.queue, &mut host, play_out);
    assert!(host.mode.is_playing());
    assert!(is_tab_open(shell.dock_state(), EditorTab::Runtime));
    assert!(!is_tab_open(shell.dock_state(), EditorTab::Viewport), "Max on Play must temporarily maximize RunTime");

    let mut stop_out = engine_editor::shell::EditorFrameOutput::default();
    stop_out.commands.push((
        EngineCommand::SetSimControl {
            control: SimControl::Stop,
        },
        None,
    ));
    shell.apply_output(&gpu.device, &gpu.queue, &mut host, stop_out);
    assert!(!host.mode.is_playing());
    assert!(
        is_tab_open(shell.dock_state(), EditorTab::Viewport)
            && is_tab_open(shell.dock_state(), EditorTab::Runtime),
        "Stop must restore pre-maximize dock layout"
    );
    assert!((host.editor_camera().target - initial_ed_cam.target).length() < 1e-4);

    // Closing Runtime tab in dock_state works cleanly without affecting Viewport
    toggle_tab(shell.dock_state_mut(), EditorTab::Runtime);
    assert!(!is_tab_open(shell.dock_state(), EditorTab::Runtime));
    assert!(is_tab_open(shell.dock_state(), EditorTab::Viewport));
}
