mod app;
mod camera;
mod footprint_atlas;
mod palette;
mod renderer;
mod splat;

use app::PixelGsApp;
use camera::OrbitCamera;
use palette::builtin_palettes;
use renderer::pipeline::SplatRenderer;
use renderer::settings::RenderSettings;
use splat::baker::{bake_scene_script, preset_floating_island};
use splat::loader::load_asset_from_path;
use std::path::{Path, PathBuf};
use winit::event_loop::{ControlFlow, EventLoop};

fn run_headless_render(
    scene_path: Option<&Path>,
    out_path: &Path,
    width: u32,
    height: u32,
    pixel_scale: u32,
    time_sec: f32,
) -> Result<(), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No suitable WebGPU adapter found".to_string())?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor::default(),
        None,
    ))
    .map_err(|e| format!("request_device failed: {e}"))?;

    let world = match scene_path {
        Some(p) => load_asset_from_path(p, None)?.0,
        None => bake_scene_script(&preset_floating_island(), None),
    };

    let palettes = builtin_palettes();
    let mut settings = RenderSettings::default();
    settings.pixel_scale = pixel_scale.clamp(1, 8);
    settings.background_srgb = world.background;

    let pal_idx = world
        .default_palette
        .as_deref()
        .and_then(|n| palettes.iter().position(|p| p.name.eq_ignore_ascii_case(n)))
        .unwrap_or(0);

    let mut camera = OrbitCamera::new_isometric();
    camera.frame_bounds(world.center(), world.radius());

    let mut renderer = SplatRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        width,
        height,
        settings.pixel_scale,
        &world,
        &palettes[pal_idx],
        &settings,
    );

    let dummy = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless_dummy"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = dummy.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.encode_frame(&queue, &mut encoder, &view, &camera, &settings, time_sec);
    queue.submit(Some(encoder.finish()));
    device.poll(wgpu::Maintain::Wait);

    let (ew, eh) = renderer.export_png(&device, &queue, out_path, settings.pixel_scale)?;
    println!(
        "Rendered '{}' ({} splats) -> {} ({}x{})",
        world.name,
        world.splats.len(),
        out_path.display(),
        ew,
        eh
    );
    Ok(())
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // CLI options:
    //   pixel-gs [scenes/floating_island.ron]
    //   pixel-gs --scene scenes/retro_monolith.json --headless-render out.png --scale 3 --time 1.5
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut initial_scene: Option<PathBuf> = None;
    let mut headless_out: Option<PathBuf> = None;
    let mut pixel_scale: u32 = 3;
    let mut time_sec: f32 = 0.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" if i + 1 < args.len() => {
                initial_scene = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--headless-render" if i + 1 < args.len() => {
                headless_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--scale" if i + 1 < args.len() => {
                pixel_scale = args[i + 1].parse().unwrap_or(3);
                i += 2;
            }
            "--time" if i + 1 < args.len() => {
                time_sec = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            s if !s.starts_with('-') => {
                initial_scene = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    if let Some(out_path) = headless_out {
        if let Err(err) = run_headless_render(
            initial_scene.as_deref(),
            &out_path,
            960,
            600,
            pixel_scale,
            time_sec,
        ) {
            eprintln!("Headless render error: {err}");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("Failed to create winit EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = PixelGsApp::new(initial_scene);
    event_loop
        .run_app(&mut app)
        .expect("EventLoop terminated with error");
}
