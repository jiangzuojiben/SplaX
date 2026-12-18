use engine_core::lighting::AreaLightShape;
use engine_render_config::render_settings::{
    ShadowFilterMode, StylizationPipelineMode, UpscalerMode,
};
use engine_ecs::components::{Parent, PointLightComp, RectLightComp, SpotLightComp, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use engine_vfs::ProjectContext;
use glam::Vec3;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct BenchConfig {
    width: u32,
    height: u32,
    frames: usize,
    filter: Option<String>,
    mode: String,
    json_out: Option<PathBuf>,
    project_dir: Option<PathBuf>,
    custom_scene: Option<String>,
    custom_play: Option<bool>,
    no_orbit: bool,
}

impl BenchConfig {
    fn parse() -> Self {
        let mut cfg = Self {
            width: 1920,
            height: 1080,
            frames: 60,
            filter: None,
            mode: "all".to_string(),
            json_out: None,
            project_dir: None,
            custom_scene: None,
            custom_play: None,
            no_orbit: false,
        };
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--width" | "-w" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                        cfg.width = v;
                        i += 1;
                    }
                }
                "--height" | "-h" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                        cfg.height = v;
                        i += 1;
                    }
                }
                "--frames" | "-n" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                        cfg.frames = v;
                        i += 1;
                    }
                }
                "--filter" | "-f" => {
                    if let Some(v) = args.get(i + 1) {
                        cfg.filter = Some(v.clone());
                        i += 1;
                    }
                }
                "--mode" | "-m" => {
                    if let Some(v) = args.get(i + 1) {
                        cfg.mode = v.clone();
                        i += 1;
                    }
                }
                "--json-out" | "--json" => {
                    if let Some(v) = args.get(i + 1) {
                        cfg.json_out = Some(PathBuf::from(v));
                        i += 1;
                    }
                }
                "--project" => {
                    if let Some(v) = args.get(i + 1) {
                        cfg.project_dir = Some(PathBuf::from(v));
                        i += 1;
                    }
                }
                "--scene" => {
                    if let Some(v) = args.get(i + 1) {
                        cfg.custom_scene = Some(v.clone());
                        i += 1;
                    }
                }
                "--play" => {
                    cfg.custom_play = Some(true);
                }
                "--edit" => {
                    cfg.custom_play = Some(false);
                }
                "--no-orbit" => {
                    cfg.no_orbit = true;
                }
                _ => {}
            }
            i += 1;
        }
        cfg
    }
}

#[derive(Clone, Debug, serde::Serialize)]
struct ScenarioReport {
    name: String,
    scene: String,
    width: u32,
    height: u32,
    splat_count: u32,
    entity_count: usize,
    stream_warmup_frames: usize,
    stream_peak_ms: f32,
    stream_peak_frame: usize,
    stream_peak_after_f0_ms: f32,
    stream_p95_ms: f32,
    pipelined_fps: f32,
    pipelined_avg_ms: f32,
    pipelined_p95_ms: f32,
    pipelined_p99_ms: f32,
    pipelined_max_ms: f32,
    cpu_avg_ms: f32,
    cpu_tick_avg_ms: f32,
    cpu_encode_avg_ms: f32,
    cpu_p95_ms: f32,
    serial_frame_avg_ms: f32,
    gpu_prof_total_ms: f32,
    gpu_prof_p95_ms: f32,
    gpu_prof_max_ms: f32,
    gpu_unaccounted_ms: f32,
    pass_60fps: bool,
    top_gpu_passes: Vec<(String, f32)>,
    all_gpu_passes: Vec<(String, f32)>,
    top_cpu_stages: Vec<(String, f32)>,
    scene_bounds_min: [f32; 3],
    scene_bounds_max: [f32; 3],
    bvh_leaf_stats: BvhLeafStats,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
struct BvhLeafStats {
    total_clusters: usize,
    subdivided_parent_clusters: usize,
    active_bvh_leaves: usize,
    active_instances: usize,
    leaf_max_axis_p50: f32,
    leaf_max_axis_p75: f32,
    leaf_max_axis_p95: f32,
    leaf_max_axis_max: f32,
    avg_overlapping_leaves_per_leaf: f32,
    max_overlapping_leaves_per_leaf: usize,
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone, Copy)]
enum StressAugment {
    None,
    OrbitAndExtraLights { point_lights: usize, spot_lights: usize, area_lights: usize, cast_shadows: bool },
    PainterlyImpasto,
    PainterlyMegaLights { point_lights: usize, area_lights: usize, vol_fog: bool },
    NativeRawPbrMega {
        upscaler: UpscalerMode,
        render_scale: f32,
        point_lights: usize,
        spot_lights: usize,
        area_lights: usize,
        vol_fog: bool,
    },
    EcsWorldStress { extra_entities: usize, point_lights: usize, area_lights: usize, mpm_impulses: bool },
    MpmImpulses,
}

struct ScenarioSpec {
    name: String,
    scene: String,
    play_mode: bool,
    orbit_camera: bool,
    augment: StressAugment,
}

fn wait_for_gpu_fence(device: &wgpu::Device, queue: &wgpu::Queue) {
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    queue.on_submitted_work_done(move || {
        flag.store(true, Ordering::Release);
    });
    while !done.load(Ordering::Acquire) {
        device.poll(wgpu::Maintain::Wait);
    }
}

fn augment_host(host: &mut EngineHost, gpu: &GpuContext, augment: StressAugment) {
    match augment {
        StressAugment::None | StressAugment::MpmImpulses => {}
        StressAugment::PainterlyImpasto => {
            host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
            host.state.settings.pixel_scale = 1;
            host.state.dirty.flags.insert(engine_core::dirty::DirtyFlags::VIRTUAL_SIZE);
        }
        StressAugment::PainterlyMegaLights {
            point_lights,
            area_lights,
            vol_fog,
        } => {
            host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
            host.state.settings.pixel_scale = 1;
            host.state.settings.volumetric_fog.enabled = vol_fog;
            host.state.dirty.flags.insert(engine_core::dirty::DirtyFlags::VIRTUAL_SIZE);
            augment_host(
                host,
                gpu,
                StressAugment::OrbitAndExtraLights {
                    point_lights,
                    spot_lights: 8,
                    area_lights,
                    cast_shadows: true,
                },
            );
        }
        StressAugment::NativeRawPbrMega {
            upscaler,
            render_scale,
            point_lights,
            spot_lights,
            area_lights,
            vol_fog,
        } => {
            host.state.settings.pipeline_mode = StylizationPipelineMode::None;
            host.state.settings.pixel_scale = 1;
            host.state.settings.post.upscaler_mode = upscaler;
            host.state.settings.post.render_scale = render_scale;
            host.state.settings.post.bloom_enabled = true;
            host.state.settings.lighting.shadow_filter = ShadowFilterMode::Pcss;
            host.state.settings.volumetric_fog.enabled = vol_fog;
            host.state.dirty.flags.insert(engine_core::dirty::DirtyFlags::VIRTUAL_SIZE);
            augment_host(
                host,
                gpu,
                StressAugment::OrbitAndExtraLights {
                    point_lights,
                    spot_lights,
                    area_lights,
                    cast_shadows: true,
                },
            );
        }
        StressAugment::OrbitAndExtraLights {
            point_lights,
            spot_lights,
            area_lights,
            cast_shadows,
        } => {
            let center = host.state.scene_center();
            let radius = host.state.scene_radius().max(6.0);
            for i in 0..point_lights {
                let a = (i as f32 / point_lights.max(1) as f32) * std::f32::consts::TAU;
                let ring = 0.25 + 0.65 * ((i % 5) as f32 / 4.0);
                let pos = center
                    + Vec3::new(
                        a.cos() * radius * ring,
                        1.5 + (i % 4) as f32 * 1.4,
                        a.sin() * radius * ring,
                    );
                let eid = host.state.world.spawn_blueprint(EntityBlueprint {
                    name: format!("StressPointLight_{i}"),
                    transform: Transform {
                        pos: pos.into(),
                        rot_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    ..Default::default()
                });
                host.state.world.insert_comp(
                    eid,
                    PointLightComp {
                        color: [
                            0.5 + 0.5 * (a * 1.3).sin().abs(),
                            0.5 + 0.5 * (a * 2.1 + 1.0).sin().abs(),
                            0.5 + 0.5 * (a * 0.7 + 2.0).sin().abs(),
                        ],
                        intensity: 6.0,
                        radius: (radius * 0.35).clamp(4.0, 18.0),
                        cast_shadows: cast_shadows && i < 4,
                        ..Default::default()
                    },
                );
            }
            for i in 0..spot_lights {
                let a = (i as f32 / spot_lights.max(1) as f32) * std::f32::consts::TAU;
                let pos = center + Vec3::new(a.cos() * radius * 0.5, 6.0, a.sin() * radius * 0.5);
                let eid = host.state.world.spawn_blueprint(EntityBlueprint {
                    name: format!("StressSpotLight_{i}"),
                    transform: Transform {
                        pos: pos.into(),
                        rot_deg: [-65.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    ..Default::default()
                });
                host.state.world.insert_comp(
                    eid,
                    SpotLightComp {
                        intensity: 10.0,
                        radius: 16.0,
                        cast_shadows: cast_shadows && i < 4,
                        ..Default::default()
                    },
                );
            }
            for i in 0..area_lights {
                let a = (i as f32 / area_lights.max(1) as f32) * std::f32::consts::TAU;
                let pos = center
                    + Vec3::new(
                        a.cos() * radius * 0.45,
                        4.0 + (i % 3) as f32,
                        a.sin() * radius * 0.45,
                    );
                let eid = host.state.world.spawn_blueprint(EntityBlueprint {
                    name: format!("StressAreaLight_{i}"),
                    transform: Transform {
                        pos: pos.into(),
                        rot_deg: [-30.0, (a + std::f32::consts::PI).to_degrees(), 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    ..Default::default()
                });
                host.state.world.insert_comp(
                    eid,
                    RectLightComp {
                        shape: match i % 3 {
                            0 => AreaLightShape::Rect,
                            1 => AreaLightShape::Disk,
                            _ => AreaLightShape::Tube,
                        },
                        intensity: 8.0,
                        radius: 14.0,
                        width: 2.5,
                        height: 1.5,
                        visible_to_camera: true,
                        cast_shadows: cast_shadows && i < 2,
                        ..Default::default()
                    },
                );
            }
            host.state.world.rebuild_children_and_transforms();
            host.state.dirty.mark_full_rebuild();
            let _ = gpu;
        }
        StressAugment::EcsWorldStress {
            extra_entities,
            point_lights,
            area_lights,
            mpm_impulses: _,
        } => {
            host.state.settings.pixel_scale = 1;
            host.state.dirty.flags.insert(engine_core::dirty::DirtyFlags::VIRTUAL_SIZE);
            let center = host.state.scene_center();
            let mut bps = Vec::with_capacity(extra_entities);
            for i in 0..extra_entities {
                let gx = (i % 50) as f32 * 0.6 - 15.0;
                let gz = (i / 50) as f32 * 0.6 - 12.0;
                bps.push(EntityBlueprint {
                    name: format!("StressEntity_{i}"),
                    transform: Transform {
                        pos: (center + Vec3::new(gx, (i % 5) as f32 * 0.5, gz)).into(),
                        rot_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    ..Default::default()
                });
            }
            let base_len = host.state.world.entity_ids().len();
            host.state.world.spawn_batch(bps);
            // Wire 4-deep hierarchy chains on the newly spawned entities
            let new_ids: Vec<_> = host.state.world.entity_ids()[base_len..].to_vec();
            for (i, &eid) in new_ids.iter().enumerate() {
                if i % 4 != 0 {
                    let pid = new_ids[i - 1];
                    host.state.world.insert_comp(eid, Parent(pid));
                }
            }
            augment_host(
                host,
                gpu,
                StressAugment::OrbitAndExtraLights {
                    point_lights,
                    spot_lights: 8,
                    area_lights,
                    cast_shadows: true,
                },
            );
        }
    }
}

fn run_scenario(gpu: &GpuContext, spec: &ScenarioSpec, cfg: &BenchConfig) -> ScenarioReport {
    let scene_path = Path::new(&spec.scene);
    let output_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let project_root = cfg.project_dir.as_deref().unwrap_or_else(|| Path::new("."));
    let project = ProjectContext::open_dir(project_root).expect("open workspace project");
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        output_format,
        cfg.width,
        cfg.height,
        project,
        Some(scene_path),
    );
    host.install_sample_pack(
        &engine_samples::sample_builtin_scripts(),
        &["cues/combat_cues"],
        engine_samples::sample_audio_cue_routes(),
        Arc::new(engine_samples::builtin_world_by_name),
    );

    augment_host(&mut host, gpu, spec.augment);

    if spec.play_mode {
        host.enter_play();
    }

    let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("perf_bench_output"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: output_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let dt = 1.0 / 60.0f32;

    // 1. Wait for any SPXG v2 background streaming to complete + 8 warmup frames
    let mut stream_warmup_frames = 0usize;
    let mut stream_peak_ms = 0.0f32;
    let mut stream_peak_frame = 0usize;
    let mut stream_peak_after_f0_ms = 0.0f32;
    let mut stream_frame_ms: Vec<f32> = Vec::new();
    let mut warmup_done = 0usize;
    while stream_warmup_frames < 500 {
        let streaming_active =
            host.spxg_stream_stats().active && !host.spxg_stream_stats().complete;
        let t0 = Instant::now();
        host.tick_frame(&gpu.device, &gpu.queue, dt, cfg.width, cfg.height);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_warmup_enc"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &out_view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Poll);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        if streaming_active {
            let fidx = stream_warmup_frames;
            stream_warmup_frames += 1;
            if ms > stream_peak_ms {
                stream_peak_ms = ms;
                stream_peak_frame = fidx;
            }
            if fidx > 0 {
                stream_peak_after_f0_ms = stream_peak_after_f0_ms.max(ms);
                stream_frame_ms.push(ms);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        } else {
            warmup_done += 1;
            if warmup_done >= 8 {
                break;
            }
        }
    }
    stream_frame_ms.sort_by(|a, b| a.total_cmp(b));
    let stream_p95_ms = percentile(&stream_frame_ms, 0.95);
    wait_for_gpu_fence(&gpu.device, &gpu.queue);
    host.profiler.clear();

    // Dynamic stress helper per frame (orbit camera, move subset of lights/entities, MPM impulses)
    let apply_per_frame_motion = |host: &mut EngineHost, frame_idx: usize| {
        if spec.orbit_camera {
            host.state.camera.yaw += 0.015;
        }
        let do_mpm_impulse = matches!(
            spec.augment,
            StressAugment::MpmImpulses
                | StressAugment::EcsWorldStress {
                    mpm_impulses: true,
                    ..
                }
        );
        if do_mpm_impulse && frame_idx % 20 == 5 {
            let c = host.state.scene_center();
            host.mpm
                .queue_impulse((c + Vec3::new(0.0, 1.0, 0.0)).into(), [2.5, 4.0, -1.5], 3.0);
        }
        if let StressAugment::EcsWorldStress { mpm_impulses, .. } = spec.augment {
            // Mutate transforms on 100-200 entities every frame in active world to test dirty propagation
            let limit = if mpm_impulses { 200 } else { 100 };
            let t = frame_idx as f32 * 0.05;
            if let Some(ref mut pw) = host.play_world {
                let mut count = 0usize;
                for (_e, tr) in pw.ecs.query_mut::<&mut Transform>() {
                    if count >= limit {
                        break;
                    }
                    tr.pos[1] += (t + count as f32 * 0.1).sin() * 0.005;
                    count += 1;
                }
                pw.rebuild_children_and_transforms();
            }
        }
    };

    // 2. Pipelined throughput measurement (desired_maximum_frame_latency = 2, realistic 60 FPS swapchain pacing!)
    let mut in_flight: std::collections::VecDeque<wgpu::SubmissionIndex> =
        std::collections::VecDeque::with_capacity(3);
    let mut pipelined_ms = Vec::with_capacity(cfg.frames);
    let mut cpu_ms = Vec::with_capacity(cfg.frames);
    let mut tick_ms = Vec::with_capacity(cfg.frames);
    let mut encode_ms = Vec::with_capacity(cfg.frames);
    let mut gpu_pass_acc: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut gpu_total_samples: Vec<f32> = Vec::with_capacity(cfg.frames);

    let burst_start = Instant::now();
    for frame_idx in 0..cfg.frames {
        let frame_start = Instant::now();
        // Enforce max 2 frames in flight (identical to SurfaceConfiguration::desired_maximum_frame_latency = 2):
        // wait ONLY for Frame N-2's SubmissionIndex while Frame N-1 continues executing on the GPU!
        if in_flight.len() >= 2 {
            let oldest = in_flight.pop_front().unwrap();
            gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(oldest));
        }

        apply_per_frame_motion(&mut host, frame_idx);

        let t_tick = Instant::now();
        host.tick_frame(&gpu.device, &gpu.queue, dt, cfg.width, cfg.height);
        let d_tick = t_tick.elapsed().as_secs_f32() * 1000.0;

        let t_enc = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_frame_enc"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &out_view);
        let d_enc = t_enc.elapsed().as_secs_f32() * 1000.0;

        let t_sub = Instant::now();
        let sub_idx = gpu.queue.submit(Some(enc.finish()));
        in_flight.push_back(sub_idx);
        let d_sub = t_sub.elapsed().as_secs_f32() * 1000.0;

        let d_frame = frame_start.elapsed().as_secs_f32() * 1000.0;
        pipelined_ms.push(d_frame);
        tick_ms.push(d_tick);
        encode_ms.push(d_enc);
        cpu_ms.push(d_tick + d_enc + d_sub);

        let gtot = host.renderer.last_gpu_total_ms();
        if gtot > 0.0 {
            gpu_total_samples.push(gtot);
            for p in host.renderer.last_gpu_pass_timings() {
                gpu_pass_acc.entry(p.name).or_default().push(p.gpu_ms);
            }
        }
    }
    wait_for_gpu_fence(&gpu.device, &gpu.queue);
    let burst_wall_sec = burst_start.elapsed().as_secs_f32();
    let pipelined_fps = cfg.frames as f32 / burst_wall_sec.max(1e-5);

    // 3. Serialized 10-frame check (to detect unaccounted GPU time in uninstrumented passes!)
    let serial_frames = 10usize;
    let mut serial_ms = Vec::with_capacity(serial_frames);
    let mut serial_cpu_ms = Vec::with_capacity(serial_frames);
    for frame_idx in 0..serial_frames {
        apply_per_frame_motion(&mut host, cfg.frames + frame_idx);
        let t0 = Instant::now();
        host.tick_frame(&gpu.device, &gpu.queue, dt, cfg.width, cfg.height);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_serial_enc"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &out_view);
        gpu.queue.submit(Some(enc.finish()));
        let c_ms = t0.elapsed().as_secs_f32() * 1000.0;
        wait_for_gpu_fence(&gpu.device, &gpu.queue);
        let total = t0.elapsed().as_secs_f32() * 1000.0;
        serial_cpu_ms.push(c_ms);
        serial_ms.push(total);
    }

    let prof_stats = host.profiler.stats();
    let top_cpu_stages: Vec<(String, f32)> = prof_stats
        .stages
        .iter()
        .take(10)
        .map(|s| (s.name.clone(), s.avg_ms))
        .collect();

    let mut all_gpu_passes: Vec<(String, f32)> = gpu_pass_acc
        .into_iter()
        .map(|(k, v)| {
            let avg = v.iter().sum::<f32>() / v.len().max(1) as f32;
            (k, avg)
        })
        .collect();
    all_gpu_passes.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut top_gpu_passes = all_gpu_passes.clone();
    top_gpu_passes.truncate(15);

    let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let mut pip_sorted = pipelined_ms.clone();
    pip_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut cpu_sorted = cpu_ms.clone();
    cpu_sorted.sort_by(|a, b| a.total_cmp(b));

    let pipelined_avg_ms = (burst_wall_sec * 1000.0) / cfg.frames as f32;
    let pipelined_p95_ms = percentile(&pip_sorted, 0.95);
    let pipelined_p99_ms = percentile(&pip_sorted, 0.99);
    let pipelined_max_ms = pip_sorted.last().copied().unwrap_or(0.0);
    let cpu_avg = avg(&cpu_ms);
    let serial_avg = avg(&serial_ms);
    let serial_gpu_est = (serial_avg - avg(&serial_cpu_ms)).max(0.0);
    let gpu_prof_avg = if gpu_total_samples.is_empty() {
        0.0
    } else {
        avg(&gpu_total_samples)
    };
    let mut gpu_sorted = gpu_total_samples.clone();
    gpu_sorted.sort_by(|a, b| a.total_cmp(b));
    let gpu_prof_p95_ms = percentile(&gpu_sorted, 0.95);
    let gpu_prof_max_ms = gpu_sorted.last().copied().unwrap_or(0.0);
    let gpu_unaccounted_ms = (serial_gpu_est - gpu_prof_avg).max(0.0);

    let splat_count = host.pool.splat_count;
    let entity_count = host.active_world().entity_ids().len();
    let scene_bounds_min = host.state.bounds_min.to_array();
    let scene_bounds_max = host.state.bounds_max.to_array();

    // Compute ShadowBvh leaf cluster statistics (for Option 2B feasibility & SPXG v2 parent audit)
    let bvh_leaf_stats = {
        use engine_gpu::splat_pool::CLUSTER_FLAG_SUBDIVIDED;
        use engine_splat::types::{
            INSTANCE_FLAG_ACTIVE, INSTANCE_FLAG_NO_SHADOW,
            INSTANCE_FLAG_VOLUMETRIC_MEDIA, INSTANCE_FLAG_WORLD_SPACE_LIVE,
        };
        let clusters = &host.pool.clusters_cpu;
        let instances = &host.pool.instances_cpu;
        let active_instances = instances
            .iter()
            .filter(|inst| (inst.entity_id_flags[2] & INSTANCE_FLAG_ACTIVE) != 0)
            .count();
        let mut subdivided_parent_clusters = 0usize;
        let mut leaf_aabbs: Vec<([f32; 3], [f32; 3])> = Vec::new();
        let mut max_axes: Vec<f32> = Vec::new();
        for c in clusters {
            if c.count() == 0 {
                continue;
            }
            if (c.flags() & CLUSTER_FLAG_SUBDIVIDED) != 0 {
                subdivided_parent_clusters += 1;
                continue;
            }
            let Some(inst) = instances.get(c.instance_idx as usize) else {
                continue;
            };
            let iflags = inst.entity_id_flags[2];
            if (iflags & INSTANCE_FLAG_ACTIVE) == 0
                || (iflags & (INSTANCE_FLAG_VOLUMETRIC_MEDIA | INSTANCE_FLAG_NO_SHADOW)) != 0
            {
                continue;
            }
            let lmin = Vec3::from(c.aabb_min);
            let lmax = Vec3::from(c.aabb_max);
            if !lmin.is_finite() || !lmax.is_finite() || lmin.x > lmax.x {
                continue;
            }
            let (wmin, wmax) = if (iflags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0 {
                (lmin, lmax)
            } else {
                let m = glam::Mat4::from_cols_array_2d(&inst.model);
                let center = (lmin + lmax) * 0.5;
                let half = (lmax - lmin) * 0.5;
                let wc = m.transform_point3(center);
                let ax = m.x_axis.truncate().abs() * half.x;
                let ay = m.y_axis.truncate().abs() * half.y;
                let az = m.z_axis.truncate().abs() * half.z;
                let wh = ax + ay + az;
                (wc - wh, wc + wh)
            };
            let ext = wmax - wmin;
            max_axes.push(ext.x.max(ext.y).max(ext.z));
            leaf_aabbs.push((wmin.to_array(), wmax.to_array()));
        }
        max_axes.sort_by(|a, b| a.total_cmp(b));
        // Exact sweep-and-prune overlap count along X axis
        let mut order: Vec<usize> = (0..leaf_aabbs.len()).collect();
        order.sort_by(|&a, &b| leaf_aabbs[a].0[0].total_cmp(&leaf_aabbs[b].0[0]));
        let mut overlap_counts = vec![0usize; leaf_aabbs.len()];
        for i in 0..order.len() {
            let a = order[i];
            let (amin, amax) = leaf_aabbs[a];
            for j in (i + 1)..order.len() {
                let b = order[j];
                let (bmin, bmax) = leaf_aabbs[b];
                if bmin[0] > amax[0] {
                    break;
                }
                if amin[1] <= bmax[1]
                    && amax[1] >= bmin[1]
                    && amin[2] <= bmax[2]
                    && amax[2] >= bmin[2]
                {
                    overlap_counts[a] += 1;
                    overlap_counts[b] += 1;
                }
            }
        }
        let avg_overlap = if overlap_counts.is_empty() {
            0.0
        } else {
            overlap_counts.iter().sum::<usize>() as f32 / overlap_counts.len() as f32
        };
        let max_overlap = overlap_counts.iter().copied().max().unwrap_or(0);
        BvhLeafStats {
            total_clusters: clusters.len(),
            subdivided_parent_clusters,
            active_bvh_leaves: leaf_aabbs.len(),
            active_instances,
            leaf_max_axis_p50: percentile(&max_axes, 0.50),
            leaf_max_axis_p75: percentile(&max_axes, 0.75),
            leaf_max_axis_p95: percentile(&max_axes, 0.95),
            leaf_max_axis_max: max_axes.last().copied().unwrap_or(0.0),
            avg_overlapping_leaves_per_leaf: avg_overlap,
            max_overlapping_leaves_per_leaf: max_overlap,
        }
    };

    ScenarioReport {
        name: spec.name.clone(),
        scene: spec.scene.clone(),
        width: cfg.width,
        height: cfg.height,
        splat_count,
        entity_count,
        stream_warmup_frames,
        stream_peak_ms,
        stream_peak_frame,
        stream_peak_after_f0_ms,
        stream_p95_ms,
        pipelined_fps,
        pipelined_avg_ms,
        pipelined_p95_ms,
        pipelined_p99_ms,
        pipelined_max_ms,
        cpu_avg_ms: cpu_avg,
        cpu_tick_avg_ms: avg(&tick_ms),
        cpu_encode_avg_ms: avg(&encode_ms),
        cpu_p95_ms: percentile(&cpu_sorted, 0.95),
        serial_frame_avg_ms: serial_avg,
        gpu_prof_total_ms: gpu_prof_avg,
        gpu_prof_p95_ms,
        gpu_prof_max_ms,
        gpu_unaccounted_ms,
        pass_60fps: pipelined_avg_ms <= 16.67 && pipelined_p95_ms <= 16.67 && gpu_prof_p95_ms <= 16.67,
        top_gpu_passes,
        all_gpu_passes,
        top_cpu_stages,
        scene_bounds_min,
        scene_bounds_max,
        bvh_leaf_stats,
    }
}

fn main() {
    let cfg = BenchConfig::parse();
    let gpu = GpuContext::new_headless().expect("headless GPU init");
    let info = gpu.adapter.get_info();
    let has_ts = gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    println!(
        "=== SplaX Extreme Performance Benchmark ({}x{}, {} frames) ===",
        cfg.width, cfg.height, cfg.frames
    );
    println!(
        "Adapter: {} ({:?}, {:?}) | TIMESTAMP_QUERY={}",
        info.name, info.device_type, info.backend, has_ts
    );

    let mut specs: Vec<ScenarioSpec> = Vec::new();
    if let Some(ref custom_scene) = cfg.custom_scene {
        let orbit = !cfg.no_orbit;
        match cfg.custom_play {
            Some(play_mode) => {
                specs.push(ScenarioSpec {
                    name: if play_mode {
                        "custom_play".to_string()
                    } else {
                        "custom_edit".to_string()
                    },
                    scene: custom_scene.clone(),
                    play_mode,
                    orbit_camera: orbit,
                    augment: StressAugment::None,
                });
            }
            None => {
                specs.push(ScenarioSpec {
                    name: "custom_edit".to_string(),
                    scene: custom_scene.clone(),
                    play_mode: false,
                    orbit_camera: orbit,
                    augment: StressAugment::None,
                });
                specs.push(ScenarioSpec {
                    name: "custom_play".to_string(),
                    scene: custom_scene.clone(),
                    play_mode: true,
                    orbit_camera: orbit,
                    augment: StressAugment::None,
                });
            }
        }
    } else {
    let mk = |name: &str, scene: &str, play_mode: bool, orbit_camera: bool, augment: StressAugment| {
        ScenarioSpec {
            name: name.to_string(),
            scene: scene.to_string(),
            play_mode,
            orbit_camera,
            augment,
        }
    };
    if cfg.mode == "all" || cfg.mode == "scenes" {
        specs.extend([
            mk("bistro_showcase", "scenes/bistro_showcase.ron", true, true, StressAugment::None),
            mk("sponza_showcase", "scenes/sponza_showcase.ron", true, true, StressAugment::None),
            mk("painterly_impasto", "scenes/painterly_impasto_showcase.ron", true, true, StressAugment::None),
            mk("pbr_lighting", "scenes/pbr_lighting_showcase.ron", true, true, StressAugment::None),
            mk("dual_track_volumetric", "scenes/dual_track_volumetric_showcase.ron", true, true, StressAugment::None),
            mk("smolder_volumetric", "scenes/smolder_volumetric_showcase.ron", true, true, StressAugment::None),
            mk("mpm_stress_lab", "scenes/mpm_stress_lab.ron", true, true, StressAugment::MpmImpulses),
            mk("living_world", "scenes/living_world.ron", true, true, StressAugment::None),
            mk("chemistry_destruct", "scenes/chemistry_destruct_lab.ron", true, true, StressAugment::None),
            mk("vfx_contact_lab", "scenes/vfx_contact_lab.ron", true, true, StressAugment::None),
            mk("wind_field_lab", "scenes/wind_field_lab.ron", true, true, StressAugment::None),
            mk("diorama_micro_motion", "scenes/diorama_micro_motion_lab.ron", true, true, StressAugment::None),
        ]);
    }
    if cfg.mode == "all" || cfg.mode == "extreme" {
        specs.extend([
            mk("EXTREME_bistro_mega_lights", "scenes/bistro_showcase.ron", true, true, StressAugment::OrbitAndExtraLights {
                point_lights: 96, spot_lights: 16, area_lights: 24, cast_shadows: true,
            }),
            mk("EXTREME_bistro_painterly", "scenes/bistro_showcase.ron", true, true, StressAugment::PainterlyImpasto),
            mk("EXTREME_pbr_256_lights", "scenes/pbr_lighting_showcase.ron", true, true, StressAugment::OrbitAndExtraLights {
                point_lights: 220, spot_lights: 36, area_lights: 32, cast_shadows: true,
            }),
            mk("EXTREME_ecs_2000_world", "scenes/living_world.ron", true, true, StressAugment::EcsWorldStress {
                extra_entities: 2000, point_lights: 64, area_lights: 16, mpm_impulses: false,
            }),
            mk("EXTREME_bistro_raw_pbr_1080p", "scenes/bistro_showcase.ron", true, true, StressAugment::NativeRawPbrMega {
                upscaler: UpscalerMode::Taa, render_scale: 1.0, point_lights: 128, spot_lights: 16, area_lights: 24, vol_fog: true,
            }),
            mk("EXTREME_sponza_raw_pbr_1080p", "scenes/sponza_showcase.ron", true, true, StressAugment::NativeRawPbrMega {
                upscaler: UpscalerMode::Fsr2Temporal, render_scale: 0.75, point_lights: 64, spot_lights: 12, area_lights: 16, vol_fog: true,
            }),
            mk("EXTREME_bistro_paint_mega", "scenes/bistro_showcase.ron", true, true, StressAugment::PainterlyMegaLights {
                point_lights: 96, area_lights: 16, vol_fog: true,
            }),
            mk("EXTREME_all_systems_mega", "scenes/living_world.ron", true, true, StressAugment::EcsWorldStress {
                extra_entities: 2000, point_lights: 96, area_lights: 24, mpm_impulses: true,
            }),
        ]);
    }
    }

    let mut reports = Vec::new();
    println!(
        "\n{:<28} {:>9} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6}",
        "Scenario", "Splats", "FPS", "Avg ms", "P95 ms", "CPU ms", "GPU ts", "GPU p95", "Serial", "60FPS"
    );
    println!("{}", "-".repeat(110));

    for spec in &specs {
        if let Some(ref f) = cfg.filter {
            if !spec.name.to_ascii_lowercase().contains(&f.to_ascii_lowercase()) {
                continue;
            }
        }
        let r = run_scenario(&gpu, spec, &cfg);
        println!(
            "{:<28} {:>9} {:>7.1} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>6}",
            r.name,
            r.splat_count,
            r.pipelined_fps,
            r.pipelined_avg_ms,
            r.pipelined_p95_ms,
            r.cpu_avg_ms,
            r.gpu_prof_total_ms,
            r.gpu_prof_p95_ms,
            r.serial_frame_avg_ms,
            if r.pass_60fps { "PASS" } else { "FAIL" }
        );
        if !r.top_gpu_passes.is_empty() {
            let gpu_str: Vec<String> = r
                .top_gpu_passes
                .iter()
                .take(12)
                .map(|(n, ms)| format!("{n}={ms:.2}ms"))
                .collect();
            println!("   GPU top: {}", gpu_str.join(", "));
        }
        println!(
            "   Bounds: min={:?} max={:?} | BVH: total_clusters={} subdivided_parents={} active_leaves={} active_insts={} | leaf_max_axis P50={:.2}m P75={:.2}m P95={:.2}m Max={:.2}m | overlap avg={:.2} max={}",
            r.scene_bounds_min,
            r.scene_bounds_max,
            r.bvh_leaf_stats.total_clusters,
            r.bvh_leaf_stats.subdivided_parent_clusters,
            r.bvh_leaf_stats.active_bvh_leaves,
            r.bvh_leaf_stats.active_instances,
            r.bvh_leaf_stats.leaf_max_axis_p50,
            r.bvh_leaf_stats.leaf_max_axis_p75,
            r.bvh_leaf_stats.leaf_max_axis_p95,
            r.bvh_leaf_stats.leaf_max_axis_max,
            r.bvh_leaf_stats.avg_overlapping_leaves_per_leaf,
            r.bvh_leaf_stats.max_overlapping_leaves_per_leaf,
        );
        if !r.top_cpu_stages.is_empty() {
            let cpu_str: Vec<String> = r
                .top_cpu_stages
                .iter()
                .take(6)
                .map(|(n, ms)| format!("{n}={ms:.2}ms"))
                .collect();
            println!("   CPU top: {} (tick={:.2}ms enc={:.2}ms)", cpu_str.join(", "), r.cpu_tick_avg_ms, r.cpu_encode_avg_ms);
        }
        if r.stream_warmup_frames > 0 {
            println!(
                "   Stream: {} frames, peak={:.2}ms (f{}), after_f0_peak={:.2}ms, p95={:.2}ms",
                r.stream_warmup_frames,
                r.stream_peak_ms,
                r.stream_peak_frame,
                r.stream_peak_after_f0_ms,
                r.stream_p95_ms
            );
        }
        reports.push(r);
    }

    let passed = reports.iter().filter(|r| r.pass_60fps).count();
    println!("\nSummary: {passed}/{} scenarios passed 60 FPS gate (avg <= 16.67ms & P95 <= 16.67ms).", reports.len());

    if let Some(ref p) = cfg.json_out {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let text = serde_json::to_string_pretty(&reports).unwrap();
        std::fs::write(p, text).expect("write json report");
        println!("Saved JSON report to {}", p.display());
    }
}
