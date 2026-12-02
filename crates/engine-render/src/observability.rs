use crate::pipeline::SplatRenderer;
use crate::settings::{DebugView, RenderSettings};
use engine_core::camera::OrbitCamera;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_splat::types::SplatGpu;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Save raw tightly packed RGBA8 pixels to a PNG file (creating parent directories as needed).
pub fn save_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Image dimensions overflowed".to_string())?;
    if rgba.len() != expected {
        return Err(format!(
            "RGBA8 buffer size mismatch: got {}, expected {expected}",
            rgba.len()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Create dir failed: {e}"))?;
        }
    }
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| "Failed constructing RgbaImage".to_string())?;
    img.save_with_format(path, image::ImageFormat::Png)
        .map_err(|e| format!("Failed saving PNG {}: {e}", path.display()))
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DiffReport {
    pub width: u32,
    pub height: u32,
    pub rmse: f64,
    pub psnr_db: f64,
    pub max_channel_delta: u8,
    pub changed_pixels: u64,
    pub total_pixels: u64,
    pub changed_pct: f64,
    pub bbox_changed: Option<[u32; 4]>,
    pub passed: bool,
}

/// Render an N-angle turnaround contact sheet into a single crisp PNG so multimodal agents
/// can verify 3D silhouette consistency in one image (inspired by Ink Studio `turn`).
#[allow(clippy::too_many_arguments)]
pub fn render_turnaround_contact_sheet(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    pool: &GpuSplatPool,
    cpu_splats: &[SplatGpu],
    base_camera: &OrbitCamera,
    settings: &RenderSettings,
    angles: u32,
    cols: u32,
    tile_w: u32,
    tile_h: u32,
    elapsed_time: f32,
    out_path: &Path,
) -> Result<(u32, u32), String> {
    let angles = angles.clamp(1, 16);
    let cols = cols.clamp(1, angles);
    let rows = angles.div_ceil(cols);
    let tile_w = tile_w.max(64);
    let tile_h = tile_h.max(64);

    renderer.ensure_virtual_size(device, tile_w, tile_h, settings.pixel_scale);
    let (vw, vh) = renderer.virtual_size();
    let cell_w = vw * settings.pixel_scale.max(1);
    let cell_h = vh * settings.pixel_scale.max(1);

    let sheet_w = cell_w * cols;
    let sheet_h = cell_h * rows;
    let mut sheet = vec![20u8; (sheet_w * sheet_h * 4) as usize];
    for a in sheet.iter_mut().skip(3).step_by(4) {
        *a = 255;
    }

    for i in 0..angles {
        let mut cam = base_camera.clone();
        cam.yaw = base_camera.yaw + (i as f32 / angles as f32) * std::f32::consts::TAU;

        // Single RenderGraph execution directly to RGBA8 (zero dummy texture, zero double-resolve)
        let (rw, rh, rgba) = renderer.render_frame_to_rgba8(
            device,
            queue,
            pool,
            cpu_splats,
            &cam,
            settings,
            elapsed_time,
            settings.pixel_scale,
        );
        let cx = (i % cols) * cell_w;
        let cy = (i / cols) * cell_h;
        let copy_w = rw.min(cell_w);
        let copy_h = rh.min(cell_h);

        for y in 0..copy_h {
            let src_off = (y * rw * 4) as usize;
            let dst_off = (((cy + y) * sheet_w + cx) * 4) as usize;
            let len = (copy_w * 4) as usize;
            sheet[dst_off..dst_off + len].copy_from_slice(&rgba[src_off..src_off + len]);
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    image::save_buffer_with_format(
        out_path,
        &sheet,
        sheet_w,
        sheet_h,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("Failed to save turnaround contact sheet: {e}"))?;

    Ok((sheet_w, sheet_h))
}

/// Export multi-pass diagnostic captures (`final.png`, `normals.png`, `depth.png`, `kind.png`,
/// plus a combined 2x2 `quad_debug.png`).
#[allow(clippy::too_many_arguments)]
pub fn render_diagnostic_passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    pool: &GpuSplatPool,
    cpu_splats: &[SplatGpu],
    camera: &OrbitCamera,
    base_settings: &RenderSettings,
    width: u32,
    height: u32,
    elapsed_time: f32,
    out_dir: &Path,
) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    renderer.ensure_virtual_size(device, width.max(64), height.max(64), base_settings.pixel_scale);
    let (vw, vh) = renderer.virtual_size();
    let rw = vw * base_settings.pixel_scale.max(1);
    let rh = vh * base_settings.pixel_scale.max(1);

    let passes = [
        ("final", DebugView::Final),
        ("normals", DebugView::Normals),
        ("depth", DebugView::Depth),
        ("kind", DebugView::KindId),
    ];

    let mut written = Vec::new();
    let mut quad = vec![0u8; (rw * 2 * rh * 2 * 4) as usize];

    for (idx, (label, dv)) in passes.iter().enumerate() {
        let (ew, eh, rgba) = if idx == 0 {
            // Project, sort & rasterize the virtual G-Buffer ONCE on the first diagnostic view
            let mut s = base_settings.clone();
            s.debug_view = *dv;
            renderer.render_frame_to_rgba8(
                device,
                queue,
                pool,
                cpu_splats,
                camera,
                &s,
                elapsed_time,
                s.pixel_scale,
            )
        } else {
            // Reuse extracted virtual MRTs for normals/depth/kind without re-rasterizing splats!
            renderer.render_retained_debug_rgba8(
                device,
                queue,
                base_settings,
                *dv,
                base_settings.pixel_scale,
            )
        };

        let out_file = out_dir.join(format!("{label}.png"));
        image::save_buffer_with_format(
            &out_file,
            &rgba,
            ew,
            eh,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .map_err(|e| format!("Failed saving {}: {e}", out_file.display()))?;
        written.push(out_file.display().to_string());

        let ox = (idx as u32 % 2) * rw;
        let oy = (idx as u32 / 2) * rh;
        for y in 0..eh.min(rh) {
            let src = (y * ew * 4) as usize;
            let dst = (((oy + y) * (rw * 2) + ox) * 4) as usize;
            let len = (ew.min(rw) * 4) as usize;
            quad[dst..dst + len].copy_from_slice(&rgba[src..src + len]);
        }
    }

    let quad_path = out_dir.join("quad_debug.png");
    image::save_buffer_with_format(
        &quad_path,
        &quad,
        rw * 2,
        rh * 2,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("Failed saving quad_debug.png: {e}"))?;
    written.push(quad_path.display().to_string());
    Ok(written)
}

/// Quantitative pixel regression diff between two PNG images (with optional amplified diff heatmap).
pub fn diff_png_files(
    baseline: &Path,
    candidate: &Path,
    out_diff: Option<&Path>,
    max_rmse: f64,
    max_diff_pct: f64,
) -> Result<DiffReport, String> {
    let a = image::open(baseline)
        .map_err(|e| format!("Failed to open baseline {}: {e}", baseline.display()))?
        .to_rgba8();
    let b = image::open(candidate)
        .map_err(|e| format!("Failed to open candidate {}: {e}", candidate.display()))?
        .to_rgba8();

    if a.dimensions() != b.dimensions() {
        return Err(format!(
            "Dimension mismatch: baseline {:?} vs candidate {:?}",
            a.dimensions(),
            b.dimensions()
        ));
    }

    let (w, h) = a.dimensions();
    let total_pixels = (w as u64) * (h as u64);
    let mut sq_err_sum = 0.0f64;
    let mut max_delta = 0u8;
    let mut changed_pixels = 0u64;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut heatmap = out_diff.map(|_| vec![0u8; (w * h * 4) as usize]);

    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let dr = (pa[0] as i32 - pb[0] as i32).unsigned_abs() as u8;
            let dg = (pa[1] as i32 - pb[1] as i32).unsigned_abs() as u8;
            let db = (pa[2] as i32 - pb[2] as i32).unsigned_abs() as u8;
            let m = dr.max(dg).max(db);
            max_delta = max_delta.max(m);

            for d in [dr, dg, db] {
                let df = d as f64 / 255.0;
                sq_err_sum += df * df;
            }
            if m > 0 {
                changed_pixels += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            if let Some(ref mut hm) = heatmap {
                let idx = ((y * w + x) * 4) as usize;
                let amp = (m as u16 * 6).min(255) as u8;
                hm[idx] = amp;
                hm[idx + 1] = (amp / 4).min(255);
                hm[idx + 2] = if m > 0 { 160 } else { pa[2] / 4 };
                hm[idx + 3] = 255;
            }
        }
    }

    let mse = sq_err_sum / ((total_pixels.max(1) * 3) as f64);
    let rmse = mse.sqrt();
    let psnr_db = if mse <= 1e-12 {
        99.9
    } else {
        -10.0 * mse.log10()
    };
    let changed_pct = (changed_pixels as f64 / total_pixels.max(1) as f64) * 100.0;
    let bbox_changed = if changed_pixels > 0 {
        Some([min_x, min_y, max_x, max_y])
    } else {
        None
    };

    if let (Some(path), Some(hm)) = (out_diff, heatmap) {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        image::save_buffer_with_format(path, &hm, w, h, image::ColorType::Rgba8, image::ImageFormat::Png)
            .map_err(|e| format!("Failed to save diff heatmap: {e}"))?;
    }

    let passed = rmse <= max_rmse && changed_pct <= max_diff_pct;
    Ok(DiffReport {
        width: w,
        height: h,
        rmse,
        psnr_db,
        max_channel_delta: max_delta,
        changed_pixels,
        total_pixels,
        changed_pct,
        bbox_changed,
        passed,
    })
}
