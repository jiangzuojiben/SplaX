//! REQ-05 L3 Runtime Multi-Viewport & Dual-Camera Regression Tests.
//!
//! Verifies at the `engine-runtime` layer (zero Studio/egui dependencies):
//! 1. Strict `editor_camera()` vs `play_camera()` isolation, read-only Edit `VirtualCameraComp`
//!    preview, `play_fallback_camera` isolating script & Play scene transition writes from
//!    `state.camera`, brain invalidation when all VCams are disabled, explicit `AudioListenerComp`
//!    preservation & virtual-pose priority in `step_play_audio_tick`, and standalone player free
//!    orbit with a static primary `CameraComp`.
//! 2. Hidden/zero-visible-pane frames (`step_frame_without_viewports`) draining ticks, preserving
//!    `render_runs`, keeping >16 fluid impulses strictly bounded with zero stale burst, and
//!    applying a subsequent visible impulse cleanly.
//! 3. Multi-viewport orchestration (`begin_render_frame` -> `encode_viewport_render` ->
//!    `end_render_frame`) with anchor switching, opposite sides of a water plane, moving RTT
//!    camera producer-before-consumer order, and single-view `encode_render_to_view` /
//!    `render_frame_to_rgba8` / `render_retained_debug_rgba8` compatibility.

use crate::audio::step_play_audio_tick;
use crate::host::{AnchorViewportPolicy, EngineHost, ViewportRenderRequest};
use engine_audio::AudioListenerComp;
use engine_cinematics::{CameraAimMode, CameraBodyMode, VirtualCameraComp};
use engine_command::command::{CommandSource, EngineCommand};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{CameraComp, EffectiveActive, Transform};
use engine_ecs::{EntityBlueprint, EntityId, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_render::{ExtractPolicy, ViewportId};
use engine_render_config::render_settings::{DebugView, GiTier, StylizationPipelineMode};
use engine_scene::scene_doc::SceneDoc;
use engine_volume::{VolumeComp, VolumeSourceKind};
use engine_water::WaterBodyComp;
use glam::Vec3;

fn require_gpu() -> GpuContext {
    GpuContext::new_headless()
        .expect("REQ-05 L3 GPU tests require a real GPU adapter (missing adapter is a failure)")
}

fn spawn_named(world: &mut GameWorld, name: &str, pos: [f32; 3]) -> EntityId {
    let mut bp = EntityBlueprint::default();
    bp.name = name.to_string();
    bp.transform.pos = pos;
    world.spawn_blueprint(bp)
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

fn build_test_host(gpu: &GpuContext, build_world: impl FnOnce(&mut GameWorld)) -> EngineHost {
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
        None,
    );
    let mut world = GameWorld::new(SceneMeta::default());
    build_world(&mut world);
    world.rebuild_children_and_transforms();
    let doc = SceneDoc::from_world(&world);
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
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
    host
}

#[test]
fn dual_viewport_camera_separation_audio_and_player_free_orbit() {
    let gpu = require_gpu();

    let mut cam_id_out = EntityId(0);
    let mut host = build_test_host(&gpu, |world| {
        let cube_id = spawn_named(world, "HeroProp", [0.0, 0.5, 0.0]);

        // Static primary CameraComp at (0, 2, 8)
        let cam_id = spawn_named(world, "MainGameCam", [0.0, 2.0, 8.0]);
        cam_id_out = cam_id;
        let cam_e = world.hecs_entity(cam_id).unwrap();
        let mut cc = CameraComp::default();
        cc.is_primary = true;
        cc.fov_y_deg = 52.0;
        let _ = world.ecs.insert_one(cam_e, cc);

        // VirtualCameraComp (FollowTarget) at priority 20
        let mut vc = VirtualCameraComp::default();
        vc.priority = 20;
        vc.body = CameraBodyMode::FollowTarget {
            target_entity: cube_id.0,
            offset: [0.0, 3.0, 6.0],
            damping: [0.0; 3],
            world_space_offset: true,
        };
        vc.aim = CameraAimMode::LookAtTarget {
            target_entity: cube_id.0,
            offset: [0.0, 0.0, 0.0],
            dead_zone: [0.0, 0.0],
            soft_zone: [0.0, 0.0],
            damping: 0.0,
        };
        let mut vcam_bp = EntityBlueprint::default();
        vcam_bp.name = "FollowVCam".to_string();
        vcam_bp.transform.pos = [0.0, 3.5, 6.0];
        let _vcam_id = world.spawn_blueprint(vcam_bp.with_comp("virtual_camera", &vc));
    });
    let cam_id = cam_id_out;
    let mut custom_editor_cam = OrbitCamera::new_isometric();
    custom_editor_cam.target = Vec3::new(-12.0, 4.0, -9.0);
    custom_editor_cam.distance = 15.0;
    custom_editor_cam.yaw = 1.25;
    host.state.camera = custom_editor_cam.clone();

    // 1. Edit mode: editor_camera() == state.camera, play_camera() previews FollowVCam WITHOUT mutating camera_brain!
    assert!((host.editor_camera().target - custom_editor_cam.target).length() < 1e-4);
    assert!(host.camera_brain.current_pose.is_none());
    let edit_play_cam = host.play_camera();
    assert!(
        host.camera_brain.current_pose.is_none(),
        "Edit-mode play_camera() preview must NOT mutate self.camera_brain"
    );
    assert!(
        (edit_play_cam.eye_position() - Vec3::new(0.0, 3.5, 6.0)).length() < 0.25,
        "Edit-mode play_camera() must evaluate FollowTarget VCam preview (got {:?})",
        edit_play_cam.eye_position()
    );
    assert_eq!(host.active_play_camera_name(), "FollowVCam");
    assert!(host.has_play_camera());

    // 2. Enter Play: step camera brain -> play_camera() tracks VCam, editor_camera() stays untouched!
    host.enter_play();
    let pw_pose = {
        let pw = host.play_world.as_ref().unwrap().clone_snapshot();
        host.step_camera_brain_for_world(&pw, 1.0 / 60.0)
    };
    assert!(pw_pose.is_some());
    assert!(
        (host.editor_camera().target - custom_editor_cam.target).length() < 1e-4,
        "Play mode CameraBrain must NEVER hijack editor_camera()"
    );
    assert!(
        (host.play_camera().eye_position() - Vec3::new(0.0, 3.5, 6.0)).length() < 0.25,
        "Play mode play_camera() must follow active VirtualCameraComp"
    );

    // 3. Spatial audio: active VirtualCameraComp must NOT be overridden by legacy primary CameraComp,
    //    and explicit AudioListenerComp must take precedence when present!
    {
        let play_cam = host.play_camera();
        let mut pw = host.play_world.take().unwrap();
        step_play_audio_tick(&mut pw, &mut host.audio, &play_cam, 1.0 / 60.0);
        assert_eq!(
            host.audio.primary_listener_id, 1,
            "Active VirtualCameraComp must keep virtual pose instead of legacy primary CameraComp id={}",
            cam_id.0
        );

        // Add explicit AudioListenerComp -> must override fallback listener!
        let lid = spawn_named(&mut pw, "ExplicitListener", [4.0, 1.0, -2.0]);
        let le = pw.hecs_entity(lid).unwrap();
        let mut lc = AudioListenerComp::default();
        lc.enabled = true;
        lc.is_primary = true;
        let _ = pw.ecs.insert_one(le, lc);
        pw.rebuild_children_and_transforms();
        step_play_audio_tick(&mut pw, &mut host.audio, &play_cam, 1.0 / 60.0);
        assert_eq!(
            host.audio.primary_listener_id, lid.0,
            "Explicit AudioListenerComp must be preserved"
        );
        host.play_world = Some(pw);
    }

    // 4. Disabling all VirtualCameraComps must invalidate camera_brain.current_pose (no stale pose!)
    {
        let mut pw = host.play_world.take().unwrap();
        for (_, (eff, _)) in pw.ecs.query_mut::<(&mut EffectiveActive, &VirtualCameraComp)>() {
            eff.0 = false;
        }
        let pose = host.step_camera_brain_for_world(&pw, 1.0 / 60.0);
        host.play_world = Some(pw);
        assert!(pose.is_none());
        assert!(
            host.camera_brain.current_pose.is_none() && host.camera_brain.active_vcam.is_none(),
            "Disabling all VirtualCameraComps must clear camera_brain.current_pose and active_vcam"
        );
    }

    // 5. Standalone player free-orbit contract: when no VirtualCameraComp is active and
    //    preview_game_camera == false, orbiting host.state.camera moves effective_camera() freely
    //    EVEN THOUGH a static primary CameraComp (`MainGameCam`) exists in the world!
    let before_yaw = host.effective_camera().yaw;
    host.state.camera.orbit(40.0, 0.0);
    let after_yaw = host.effective_camera().yaw;
    assert!(
        (after_yaw - before_yaw).abs() > 1e-3,
        "Standalone player free-orbit must remain active even with a static primary CameraComp (before={before_yaw}, after={after_yaw})"
    );

    // 6. Stop Play restores Edit state cleanly
    host.stop_play();
    assert!((host.editor_camera().target - custom_editor_cam.target).length() < 1e-4);
    assert!(host.camera_brain.current_pose.is_none());
}

#[test]
fn dual_viewport_hidden_frame_fluid_impulses_bounded_and_no_stale_replay_gpu() {
    let gpu = require_gpu();

    let mut host = build_test_host(&gpu, |world| {
        let vol_id = spawn_named(world, "SimSmoke", [0.0, 1.0, 0.0]);
        let vol_e = world.hecs_entity(vol_id).unwrap();
        if let Ok(mut tr) = world.ecs.get::<&mut Transform>(vol_e) {
            tr.scale = [3.0, 3.0, 3.0];
        }
        let mut vc = VolumeComp::default();
        vc.source = VolumeSourceKind::FluidSim {
            grid_res: 32,
            buoyancy: 3.0,
            vorticity: 1.5,
            dissipation: 0.98,
            fuel_rate: 1.0,
            emitter_radius: 0.35,
        };
        vc.density_scale = 3.0;
        let _ = world.ecs.insert_one(vol_e, vc);
    });
    host.state.settings.volume.enabled = true;
    host.enter_play();

    // Emit >16 fluid impulses across 20 hidden frames using step_frame_without_viewports
    let render_runs_start = host.schedule.metrics.render_runs;
    let sim_steps_start = host.renderer.vol_sim_step_count();
    for _ in 0..20u32 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
        host.renderer
            .push_fluid_impulse([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 1.5, 3.0);
        host.step_frame_without_viewports(&gpu.device, &gpu.queue);
        assert_eq!(
            host.renderer.pending_fluid_impulse_count(),
            0,
            "Each advancing hidden frame must drain fluid impulses so queue stays bounded at 0"
        );
    }
    assert_eq!(
        host.schedule.metrics.render_runs - render_runs_start,
        20,
        "Hidden frames must preserve render_runs accounting"
    );
    assert_eq!(
        host.renderer.vol_sim_step_count() - sim_steps_start,
        20,
        "Each advancing hidden frame must step 3D fluid simulation once"
    );

    // Paused hidden frames must discard transient impulses instead of accumulating past 16!
    host.pause_play();
    for _ in 0..25u32 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
        host.renderer
            .push_fluid_impulse([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 1.5, 5.0);
        host.step_frame_without_viewports(&gpu.device, &gpu.queue);
        assert_eq!(
            host.renderer.pending_fluid_impulse_count(),
            0,
            "Paused hidden frames must discard transient fluid impulses to prevent stale burst on resume"
        );
    }

    // Resume and apply ONE visible impulse -> must execute cleanly exactly once!
    host.pause_play(); // resumes
    let steps_before_vis = host.renderer.vol_sim_step_count();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
    host.renderer
        .push_fluid_impulse([0.0, 1.0, 0.0], [0.0, 1.0, 0.5], 1.5, 4.0);
    assert_eq!(host.renderer.pending_fluid_impulse_count(), 1);
    let (_t, v) = make_target(&gpu.device, 320, 180, "vis_after_hidden");
    let mut frame = host.begin_render_frame(&gpu.device, &gpu.queue, AnchorViewportPolicy::Runtime);
    assert_eq!(host.renderer.pending_fluid_impulse_count(), 0);
    assert_eq!(host.renderer.vol_sim_step_count() - steps_before_vis, 1);
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let req = ViewportRenderRequest {
            id: ViewportId::Runtime,
            output_view: &v,
            output_w: 320,
            output_h: 180,
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            target_generation: 1,
            camera: host.play_camera(),
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: true,
            profile_gpu: true,
        };
        host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut frame, &req);
        gpu.queue.submit(Some(enc.finish()));
    }
    let mut end_enc = gpu.device.create_command_encoder(&Default::default());
    host.end_render_frame(&mut end_enc, frame);
    gpu.queue.submit(Some(end_enc.finish()));
}

#[test]
fn dual_viewport_rtt_water_anchor_switch_and_single_view_compat_gpu() {
    let gpu = require_gpu();

    let mut host = build_test_host(&gpu, |world| {
        let _prop_id = spawn_named(world, "MovingProp", [0.0, 1.5, 0.0]);

        // Water body at y = 0.0 (Primary looks from above y=+3, Runtime looks from below y=-2)
        let water_id = spawn_named(world, "Lake", [0.0, 0.0, 0.0]);
        let water_e = world.hecs_entity(water_id).unwrap();
        if let Ok(mut tr) = world.ecs.get::<&mut Transform>(water_e) {
            tr.scale = [20.0, 1.0, 20.0];
        }
        let _ = world.ecs.insert_one(water_e, WaterBodyComp::default());

        // RTT camera rendering into dyn://sec_monitor
        let rtt_id = spawn_named(world, "RttCam", [0.0, 2.0, 5.0]);
        let rtt_e = world.hecs_entity(rtt_id).unwrap();
        let mut rtt_cc = CameraComp::default();
        rtt_cc.is_primary = false;
        rtt_cc.render_target = Some("dyn://sec_monitor".to_string());
        let _ = world.ecs.insert_one(rtt_e, rtt_cc);
    });
    let (_tp, vp) = make_target(&gpu.device, 320, 180, "pri_water");
    let (_tr, vr) = make_target(&gpu.device, 256, 256, "run_water");

    let mut cam_above = OrbitCamera::new_isometric();
    cam_above.target = Vec3::new(0.0, 1.5, 0.0);
    cam_above.distance = 5.0;
    cam_above.pitch = 0.35; // eye well above water y=0

    let mut cam_below = OrbitCamera::new_isometric();
    cam_below.target = Vec3::new(0.0, -1.5, 0.0);
    cam_below.distance = 3.5;
    cam_below.pitch = -0.35; // eye below water y=0

    // Frame 1: Primary anchor; Frame 2: switch to Runtime anchor (with unequal Runtime size 256x256!)
    for (idx, policy) in [AnchorViewportPolicy::Primary, AnchorViewportPolicy::Runtime]
        .into_iter()
        .enumerate()
    {
        // Pass Runtime's 256x256 to tick_frame — must NOT resize Primary from 320x180!
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 256, 256);
        let mut frame = host.begin_render_frame(&gpu.device, &gpu.queue, policy);
        let pri_anchor = policy == AnchorViewportPolicy::Primary;

        let order = if pri_anchor {
            [
                (ViewportId::Primary, &vp, 320, 180, cam_above.clone(), true),
                (ViewportId::Runtime, &vr, 256, 256, cam_below.clone(), false),
            ]
        } else {
            [
                (ViewportId::Runtime, &vr, 256, 256, cam_below.clone(), true),
                (ViewportId::Primary, &vp, 320, 180, cam_above.clone(), false),
            ]
        };
        for (vid, ov, ow, oh, cam, is_anchor) in order {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let req = ViewportRenderRequest {
                id: vid,
                output_view: ov,
                output_w: ow,
                output_h: oh,
                output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                target_generation: 1,
                camera: cam,
                is_gi_anchor: is_anchor,
                allow_cluster_cull: is_anchor,
                allow_custom_hooks: true,
                extract_policy: ExtractPolicy::FullDebugAndCapture,
                render_ui_overlay: vid == ViewportId::Runtime,
                use_export_pipeline: true,
                profile_gpu: is_anchor,
            };
            host.encode_viewport_render(&gpu.device, &gpu.queue, &mut enc, &mut frame, &req);
            gpu.queue.submit(Some(enc.finish()));
        }
        let mut end_enc = gpu.device.create_command_encoder(&Default::default());
        host.end_render_frame(&mut end_enc, frame);
        gpu.queue.submit(Some(end_enc.finish()));

        // Verify Primary stayed 320x180 and Runtime stayed 256x256 across anchor switch!
        let dp = host.renderer.viewport_diagnostics(ViewportId::Primary).unwrap();
        let dr = host.renderer.viewport_diagnostics(ViewportId::Runtime).unwrap();
        assert_eq!(dp.virtual_size, (320, 180), "Frame {idx}: Primary size must not be clobbered by Runtime");
        assert_eq!(dr.virtual_size, (256, 256), "Frame {idx}: Runtime size must stay 256x256");
        // Verify RTT slot was populated!
        assert!(
            host.renderer.dynamic_textures().get("sec_monitor").is_some(),
            "RTT dynamic texture slot must exist after ordered RTT submission"
        );
    }

    // Single-view caller-owned encoder path (`encode_render_to_view`) with RTT cameras present
    // + `render_frame_to_rgba8` + `render_retained_debug_rgba8` compatibility!
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &vp);
        gpu.queue.submit(Some(enc.finish()));
    }
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    let (rw, rh, rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        host.elapsed_anim,
        1,
    );
    assert_eq!((rw, rh), (320, 180));
    assert_eq!(rgba.len(), (rw * rh * 4) as usize);
    let (dw, dh, depth_rgba) = host.renderer.render_retained_debug_rgba8(
        &gpu.device,
        &gpu.queue,
        &eff_settings,
        DebugView::Depth,
        1,
    );
    assert_eq!((dw, dh), (320, 180));
    assert_eq!(depth_rgba.len(), (dw * dh * 4) as usize);
}
