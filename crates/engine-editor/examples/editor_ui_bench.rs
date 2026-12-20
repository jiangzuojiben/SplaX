use engine_core::lighting::AreaLightShape;
use engine_ecs::components::{Parent, PointLightComp, RectLightComp, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_editor::shell::EditorShell;
use engine_editor::viewport::EditorViewport;
use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use engine_vfs::ProjectContext;
use glam::Vec3;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn avg(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f32>() / xs.len() as f32
}

fn run_studio_mode(
    label: &str,
    gpu: &GpuContext,
    host: &mut EngineHost,
    shell: &mut EditorShell,
    ctx: &egui::Context,
    viewport: &EditorViewport,
    runtime_viewport: &EditorViewport,
    frames: usize,
    play_mode: bool,
) -> (f32, f32, f32, f32) {
    if play_mode {
        host.enter_play();
    }
    let dt = 1.0 / 60.0f32;
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1920.0, 1080.0),
        )),
        ..Default::default()
    };

    // 8 warmup frames
    for _ in 0..8 {
        let _ = ctx.run(raw_input.clone(), |c| {
            let _ = shell.draw(c, host, viewport, runtime_viewport);
        });
        host.tick_frame(&gpu.device, &gpu.queue, dt, viewport.width, viewport.height);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("editor_bench_warm"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &viewport.view);
        let sub = gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
    }

    let mut ui_ms = Vec::with_capacity(frames);
    let mut total_ms = Vec::with_capacity(frames);
    let mut in_flight: VecDeque<wgpu::SubmissionIndex> = VecDeque::with_capacity(3);

    for f in 0..frames {
        let t_frame = Instant::now();
        if in_flight.len() >= 2 {
            let oldest = in_flight.pop_front().unwrap();
            gpu.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(oldest));
        }

        host.state.camera.yaw += 0.015;
        if play_mode {
            let t = f as f32 * 0.05;
            if let Some(ref mut pw) = host.play_world {
                let mut count = 0usize;
                for (_e, tr) in pw.ecs.query_mut::<&mut Transform>() {
                    if count >= 100 {
                        break;
                    }
                    tr.pos[1] += (t + count as f32 * 0.1).sin() * 0.005;
                    count += 1;
                }
                pw.rebuild_children_and_transforms();
            }
        }

        let t_ui = Instant::now();
        let _full = ctx.run(raw_input.clone(), |c| {
            let _ = shell.draw(c, host, viewport, runtime_viewport);
        });
        let d_ui = t_ui.elapsed().as_secs_f32() * 1000.0;

        host.tick_frame(&gpu.device, &gpu.queue, dt, viewport.width, viewport.height);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("editor_bench_frame"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &viewport.view);
        let sub = gpu.queue.submit(Some(enc.finish()));
        in_flight.push_back(sub);

        let d_tot = t_frame.elapsed().as_secs_f32() * 1000.0;
        ui_ms.push(d_ui);
        total_ms.push(d_tot);
    }

    for sub in in_flight.drain(..) {
        gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
    }
    if play_mode {
        host.stop_play();
    }

    let mut ui_sorted = ui_ms.clone();
    ui_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut tot_sorted = total_ms.clone();
    tot_sorted.sort_by(|a, b| a.total_cmp(b));
    let ui_avg = avg(&ui_ms);
    let ui_p95 = percentile(&ui_sorted, 0.95);
    let tot_avg = avg(&total_ms);
    let tot_p95 = percentile(&tot_sorted, 0.95);
    let fps = 1000.0 / tot_avg.max(1e-4);
    let pass = tot_avg <= 16.67 && tot_p95 <= 16.67;
    println!(
        "{:<34} | UI avg={:>5.2}ms p95={:>5.2}ms | Total avg={:>5.2}ms p95={:>5.2}ms ({:>5.1} FPS) | {}",
        label,
        ui_avg,
        ui_p95,
        tot_avg,
        tot_p95,
        fps,
        if pass { "PASS" } else { "FAIL" }
    );
    (ui_avg, ui_p95, tot_avg, tot_p95)
}

fn main() {
    let gpu = GpuContext::new_headless().expect("headless GPU init");
    let info = gpu.adapter.get_info();
    println!(
        "=== SplaX Studio Editor 2000-Entity UI + Viewport Benchmark (1920x1080 UI, 1280x720 Viewport, 60 frames) ==="
    );
    println!("Adapter: {} ({:?})", info.name, info.backend);

    let mut egui_renderer =
        egui_wgpu::Renderer::new(&gpu.device, EditorViewport::FORMAT, None, 1, false);
    let viewport = EditorViewport::new(&gpu.device, &mut egui_renderer, 1280, 720);
    let runtime_viewport = EditorViewport::new(&gpu.device, &mut egui_renderer, 1280, 720);
    let ctx = egui::Context::default();

    let project = ProjectContext::open_dir(Path::new(".")).expect("open project");
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        EditorViewport::FORMAT,
        viewport.width,
        viewport.height,
        project,
        Some(Path::new("scenes/living_world.ron")),
    );
    host.install_sample_pack(
        &engine_samples::sample_builtin_scripts(),
        &["cues/combat_cues"],
        engine_samples::sample_audio_cue_routes(),
        Arc::new(engine_samples::builtin_world_by_name),
    );

    // Spawn 2,000 hierarchical entities + 64 point lights + 16 area lights
    let center = host.state.scene_center();
    let base_len = host.state.world.entity_ids().len();
    let mut bps = Vec::with_capacity(2000);
    for i in 0..2000usize {
        let gx = (i % 50) as f32 * 0.6 - 15.0;
        let gz = (i / 50) as f32 * 0.6 - 12.0;
        bps.push(EntityBlueprint {
            name: format!("StudioStressEntity_{i:04}"),
            transform: Transform {
                pos: (center + Vec3::new(gx, (i % 5) as f32 * 0.4, gz)).into(),
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
    }
    host.state.world.spawn_batch(bps);
    let new_ids: Vec<_> = host.state.world.entity_ids()[base_len..].to_vec();
    for (i, &eid) in new_ids.iter().enumerate() {
        if i % 4 != 0 {
            host.state.world.insert_comp(eid, Parent(new_ids[i - 1]));
        }
        if i < 64 {
            host.state.world.insert_comp(
                eid,
                PointLightComp {
                    intensity: 5.0,
                    radius: 8.0,
                    ..Default::default()
                },
            );
        } else if i < 80 {
            host.state.world.insert_comp(
                eid,
                RectLightComp {
                    shape: AreaLightShape::Rect,
                    intensity: 6.0,
                    radius: 10.0,
                    ..Default::default()
                },
            );
        }
    }
    host.state.world.rebuild_children_and_transforms();
    host.state.dirty.mark_full_rebuild();

    let mut shell = EditorShell::new("headless://bench");
    // Select an entity with multiple components so Inspector draws full widgets every frame
    shell.selected_entity = host.state.world.entity_ids().first().copied();
    println!("Scene entities: {}", host.state.world.entity_count());

    let (_, _, edit_avg, edit_p95) = run_studio_mode(
        "STUDIO_EDIT_2000_entities",
        &gpu,
        &mut host,
        &mut shell,
        &ctx,
        &viewport,
        &runtime_viewport,
        60,
        false,
    );
    let (_, _, play_avg, play_p95) = run_studio_mode(
        "STUDIO_PLAY_2000_entities_live",
        &gpu,
        &mut host,
        &mut shell,
        &ctx,
        &viewport,
        &runtime_viewport,
        60,
        true,
    );

    if edit_avg > 16.67 || edit_p95 > 16.67 || play_avg > 16.67 || play_p95 > 16.67 {
        std::process::exit(1);
    }
}
