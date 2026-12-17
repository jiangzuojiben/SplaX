use engine_ecs::components::{EntityId, Name, Transform};
use engine_ecs::world::GameWorld;
use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use glam::Vec3;
use std::path::PathBuf;

fn find_entity(world: &GameWorld, target: &str) -> EntityId {
    world
        .ecs
        .query::<(&EntityId, &Name)>()
        .iter()
        .find_map(|(_, (id, nm))| (nm.0 == target).then_some(*id))
        .unwrap_or_else(|| panic!("Entity '{target}' not found"))
}

fn readback_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let bytes_per_row_unpadded = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = bytes_per_row_unpadded.div_ceil(align) * align;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verify_readback"),
        size: (padded_bpr as u64) * (h as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("verify_copy_enc"),
    });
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
    queue.submit(std::iter::once(enc.finish()));
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for row in 0..h as usize {
        let start = row * padded_bpr as usize;
        rgba.extend_from_slice(&mapped[start..start + bytes_per_row_unpadded as usize]);
    }
    drop(mapped);
    buf.unmap();
    rgba
}

fn create_target(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("verify_rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn image_stats(rgba: &[u8]) -> (f32, f32) {
    let n = (rgba.len() / 4).max(1) as f32;
    let mut sum_luma = 0.0f64;
    let mut non_black = 0usize;
    for px in rgba.chunks_exact(4) {
        let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
        sum_luma += l;
        if px[0] > 8 || px[1] > 8 || px[2] > 8 {
            non_black += 1;
        }
    }
    ((sum_luma / n as f64) as f32, non_black as f32 / n)
}

#[test]
fn snow_stoat_runtime_edit_preview_camera_and_dual_stance_gpu_gate() {
    let gpu = GpuContext::new_headless().expect("headless wgpu adapter required");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let scene_path = repo_root.join("scenes").join("snow_stoat_painter.ron");
    assert!(
        scene_path.exists(),
        "scenes/snow_stoat_painter.ron must exist at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        960,
        600,
        Some(&scene_path),
    );
    host.install_sample_pack(
        &[(
            engine_samples::snow_stoat_preset::SNOW_STOAT_PAINTER_MODULE,
            engine_samples::snow_stoat_preset::SNOW_STOAT_PAINTER_LUAU,
        )],
        &[],
        Vec::new(),
        std::sync::Arc::new(|_| None),
    );
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 960, 600);

    // 1. Verify Edit-Mode Cinemachine / A Short Hike Camera Distance (NO SpringArm self-hit!)
    assert!(!host.mode.is_playing(), "Host starts in Edit mode");
    let game_cam = host.game_camera();
    let tele = host
        .active_camera_telemetry()
        .expect("Edit-mode RunTime preview must produce Cinemachine telemetry");
    println!(
        "[VERIFY] Edit-mode game_cam: dist={:.2}m fov={:.1}deg pitch={:.1}deg spring_clipped={}",
        game_cam.distance,
        game_cam.fov_y_deg,
        game_cam.pitch.to_degrees(),
        tele.spring_arm_clipped
    );
    assert!(
        game_cam.distance >= 7.0,
        "A Short Hike camera must stay spacious (>= 7.0m), got {:.2}m (SpringArm self-hit bug?)",
        game_cam.distance
    );
    assert!(
        !tele.spring_arm_clipped,
        "SpringArm must ignore SnowStoatHero child SDFs and remain unclipped at spawn"
    );

    // 2. Verify Edit-Mode Dual-Viewport Rendering (Scene 960x600 + RunTime 640x360) NEVER produces black!
    let (scene_tex, scene_view) = create_target(&gpu.device, 960, 600);
    let (rt_tex, rt_view) = create_target(&gpu.device, 640, 360);

    let mut enc1 = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scene_pass"),
        });
    host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc1, &scene_view);
    gpu.queue.submit(std::iter::once(enc1.finish()));

    let mut enc2 = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("runtime_secondary_pass"),
        });
    host.encode_secondary_render_to_view(
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        &rt_view,
        640,
        360,
        1,
        &game_cam,
        true,
    );
    gpu.queue.submit(std::iter::once(enc2.finish()));

    let scene_rgba = readback_rgba(&gpu.device, &gpu.queue, &scene_tex, 960, 600);
    let rt_rgba = readback_rgba(&gpu.device, &gpu.queue, &rt_tex, 640, 360);
    let (scene_luma, scene_nonblack) = image_stats(&scene_rgba);
    let (rt_luma, rt_nonblack) = image_stats(&rt_rgba);
    println!(
        "[VERIFY] Edit Scene (960x600): luma={:.1}, nonblack={:.1}% | Edit RunTime Secondary (640x360): luma={:.1}, nonblack={:.1}%",
        scene_luma,
        scene_nonblack * 100.0,
        rt_luma,
        rt_nonblack * 100.0
    );
    assert!(
        scene_luma > 60.0 && scene_nonblack > 0.95,
        "Scene Edit render must be bright winter snowfield, got luma={scene_luma:.1}"
    );
    assert!(
        rt_luma > 60.0 && rt_nonblack > 0.95,
        "RunTime Edit-mode secondary viewport must NOT be black, got luma={rt_luma:.1}, nonblack={:.1}%",
        rt_nonblack * 100.0
    );

    if let Ok(dump_dir) = std::env::var("STOAT_QC_OUT") {
        let p = PathBuf::from(&dump_dir).join("qc_runtime_edit_preview.png");
        let _ = image::save_buffer(&p, &rt_rgba, 640, 360, image::ColorType::Rgba8);
    }

    // 3. Verify Play-Mode Dual-Stance Locomotion (WASD Walk = Upright, Shift+WASD Run = 4-Leg Gallop!)
    host.enter_play();

    let step_play_frame = |host: &mut EngineHost, gpu: &GpuContext, view: &wgpu::TextureView| {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 960, 600);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("play_step"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, view);
        gpu.queue.submit(std::iter::once(enc.finish()));
    };

    // 3a. Normal D walk (20 frames = 0.33s across open snowfield) -> MUST remain upright bipedal!
    host.input.press_key("d");
    for _ in 0..20 {
        step_play_frame(&mut host, &gpu, &scene_view);
    }
    let (walk_hip_pitch, walk_pos) = {
        let pw = host.play_world.as_ref().expect("play world active");
        let hid = find_entity(pw, "StoatHipPivot");
        let rid = find_entity(pw, "SnowStoatHero");
        let hp = pw
            .ecs
            .get::<&Transform>(pw.hecs_entity(hid).unwrap())
            .unwrap()
            .rot_deg[0];
        let rp = pw
            .ecs
            .get::<&Transform>(pw.hecs_entity(rid).unwrap())
            .unwrap()
            .pos;
        (hp, rp)
    };
    println!(
        "[VERIFY] Upright Walk: hip_pitch={:.1} deg, pos={:?}",
        walk_hip_pitch, walk_pos
    );
    assert!(
        walk_pos[2].abs() > 0.3 || walk_pos[0].abs() > 0.3,
        "WASD walk must move SnowStoatHero across the snow, got pos={:?}",
        walk_pos
    );
    assert!(
        walk_hip_pitch.abs() < 18.0,
        "Normal WASD walk must stay upright bipedal (< 18 deg), got {:.1} deg",
        walk_hip_pitch
    );

    // 3b. Shift + D sprint (28 frames = 0.47s across open snowfield) -> MUST smoothly pitch down into 4-leg bounding gallop!
    host.input.press_key("shift");
    for _ in 0..28 {
        step_play_frame(&mut host, &gpu, &scene_view);
    }
    let (run_hip_pitch, run_neck_pitch, stoat_pos) = {
        let pw = host.play_world.as_ref().expect("play world active");
        let hid = find_entity(pw, "StoatHipPivot");
        let nid = find_entity(pw, "StoatNeckPivot");
        let rid = find_entity(pw, "SnowStoatHero");
        let hp = pw
            .ecs
            .get::<&Transform>(pw.hecs_entity(hid).unwrap())
            .unwrap()
            .rot_deg[0];
        let np = pw
            .ecs
            .get::<&Transform>(pw.hecs_entity(nid).unwrap())
            .unwrap()
            .rot_deg[0];
        let rp = pw
            .ecs
            .get::<&Transform>(pw.hecs_entity(rid).unwrap())
            .unwrap()
            .pos;
        (hp, np, rp)
    };
    host.input.release_key("shift");
    host.input.release_key("d");
    println!(
        "[VERIFY] 4-Leg Sprint: hip_pitch={:.1} deg, neck_counter_pitch={:.1} deg, pos={:?}",
        run_hip_pitch, run_neck_pitch, stoat_pos
    );
    assert!(
        run_hip_pitch > 50.0,
        "Shift+WASD sprint must pitch into 4-leg gallop (> 50 deg), got {:.1} deg",
        run_hip_pitch
    );
    assert!(
        run_neck_pitch < -25.0,
        "Neck must counter-pitch during 4-leg gallop (< -25 deg), got {:.1} deg",
        run_neck_pitch
    );

    // Verify Play-mode Cinemachine camera zoomed out slightly during sprint and stayed unclipped!
    let play_cam = host.game_camera();
    println!(
        "[VERIFY] Play-mode sprint game_cam: dist={:.2}m fov={:.1}deg",
        play_cam.distance, play_cam.fov_y_deg
    );
    assert!(
        play_cam.distance >= 7.0,
        "Play-mode sprint camera must remain spacious (>= 7.0m), got {:.2}m",
        play_cam.distance
    );

    // Optional visual dump of the live 4-leg snow-bounding pose from a close 3/4 side camera!
    if let Ok(dump_dir) = std::env::var("STOAT_QC_OUT") {
        let mut close_cam = play_cam.clone();
        close_cam.target = Vec3::new(stoat_pos[0], stoat_pos[1] + 0.34, stoat_pos[2]);
        close_cam.yaw = 0.45;
        close_cam.pitch = 0.20;
        close_cam.distance = 2.05;
        close_cam.fov_y_deg = 40.0;
        let (run_tex, run_view) = create_target(&gpu.device, 800, 600);
        let mut enc3 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stoat_4leg_closeup"),
            });
        host.encode_render_to_view_with_camera(
            &gpu.device,
            &gpu.queue,
            &mut enc3,
            &run_view,
            close_cam,
            false,
        );
        gpu.queue.submit(std::iter::once(enc3.finish()));
        let run_rgba = readback_rgba(&gpu.device, &gpu.queue, &run_tex, 800, 600);
        let p = PathBuf::from(&dump_dir).join("qc_stoat_4leg_run.png");
        let _ = image::save_buffer(&p, &run_rgba, 800, 600, image::ColorType::Rgba8);

        // Also dump live Play-mode RunTime view (showing A Short Hike framing + HUD!)
        let (play_tex, play_view) = create_target(&gpu.device, 960, 540);
        let mut enc4 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("runtime_play_view"),
            });
        host.encode_render_to_view_with_camera(
            &gpu.device,
            &gpu.queue,
            &mut enc4,
            &play_view,
            play_cam,
            true,
        );
        gpu.queue.submit(std::iter::once(enc4.finish()));
        let play_rgba = readback_rgba(&gpu.device, &gpu.queue, &play_tex, 960, 540);
        let p2 = PathBuf::from(&dump_dir).join("qc_runtime_play_view.png");
        let _ = image::save_buffer(&p2, &play_rgba, 960, 540, image::ColorType::Rgba8);
    }
}
