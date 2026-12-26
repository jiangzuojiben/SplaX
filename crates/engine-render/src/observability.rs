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

    let cameras: Vec<OrbitCamera> = (0..angles)
        .map(|i| {
            let mut cam = base_camera.clone();
            cam.yaw = base_camera.yaw + (i as f32 / angles as f32) * std::f32::consts::TAU;
            cam
        })
        .collect();
    let (rw, rh, frames) = renderer.render_multiview_frames_to_rgba8(
        device,
        queue,
        pool,
        cpu_splats,
        &cameras,
        settings,
        elapsed_time,
        settings.pixel_scale,
    );

    for (i, rgba) in frames.iter().enumerate() {
        let idx = i as u32;
        let cx = (idx % cols) * cell_w;
        let cy = (idx / cols) * cell_h;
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

/// Curated 3x3 diagnostic contact sheet presets for `claw render debug-sheet`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DebugSheetPreset {
    /// Final, Direct, Direct Diffuse, Direct Specular, Indirect, Shadows, Hybrid AO, False Color EV, Light Complexity
    Lighting,
    /// Final, Base Color, Normals, Roughness, Metallic, Material AO, Emissive, Shading Model, PBR Validator
    Material,
    /// Final, Direct, Indirect, Sky IBL, Near GI (SSILVB), World 3D RC, SSR, Hybrid AO, Bent Normals
    Gi,
}

impl DebugSheetPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lighting" | "light" => Some(Self::Lighting),
            "material" | "gbuffer" | "mat" => Some(Self::Material),
            "gi" | "indirect" | "gi_breakdown" => Some(Self::Gi),
            _ => None,
        }
    }

    pub fn views(self) -> [DebugView; 9] {
        match self {
            Self::Lighting => [
                DebugView::Final,
                DebugView::DirectLighting,
                DebugView::DirectDiffuse,
                DebugView::DirectSpecular,
                DebugView::IndirectLighting,
                DebugView::Shadows,
                DebugView::Ao,
                DebugView::FalseColorExposure,
                DebugView::LightComplexity,
            ],
            Self::Material => [
                DebugView::Final,
                DebugView::BaseColor,
                DebugView::Normals,
                DebugView::Roughness,
                DebugView::Metallic,
                DebugView::MaterialAo,
                DebugView::Emissive,
                DebugView::ShadingModel,
                DebugView::PbrValidator,
            ],
            Self::Gi => [
                DebugView::Final,
                DebugView::DirectLighting,
                DebugView::IndirectLighting,
                DebugView::SkyIbl,
                DebugView::SurfelVct,
                DebugView::WorldRc,
                DebugView::Ssr,
                DebugView::Ao,
                DebugView::BentNormals,
            ],
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        _ => [0u8; 7],
    }
}

fn stamp_tile_label(
    rgba: &mut [u8],
    sheet_w: u32,
    sheet_h: u32,
    ox: u32,
    oy: u32,
    tile_w: u32,
    label: &str,
) {
    let scale: u32 = if tile_w >= 320 { 2 } else { 1 };
    let pad_x = 4 * scale;
    let pad_y = 3 * scale;
    let char_step = 6 * scale;
    let text_w = (label.chars().count() as u32) * char_step;
    let box_w = (text_w + pad_x * 2).min(tile_w.saturating_sub(4));
    let box_h = 7 * scale + pad_y * 2;
    let bx = ox + 4;
    let by = oy + 4;

    // Translucent dark badge background
    for y in by..(by + box_h).min(sheet_h) {
        for x in bx..(bx + box_w).min(sheet_w) {
            let i = ((y * sheet_w + x) * 4) as usize;
            rgba[i] = (rgba[i] as u16 * 35 / 100) as u8;
            rgba[i + 1] = (rgba[i + 1] as u16 * 35 / 100) as u8;
            rgba[i + 2] = (rgba[i + 2] as u16 * 40 / 100) as u8;
            rgba[i + 3] = 255;
        }
    }

    // Crisp white 5x7 glyphs
    for (ci, ch) in label.chars().enumerate() {
        let gx = bx + pad_x + (ci as u32) * char_step;
        if gx + 5 * scale >= bx + box_w {
            break;
        }
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + rx * scale + sx;
                            let py = by + pad_y + (ry as u32) * scale + sy;
                            if px < sheet_w && py < sheet_h {
                                let i = ((py * sheet_w + px) * 4) as usize;
                                rgba[i] = 244;
                                rgba[i + 1] = 247;
                                rgba[i + 2] = 255;
                                rgba[i + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Render a 3x3 labeled diagnostic Contact Sheet PNG (9 curated `DebugView`s from a single G-Buffer!).
#[allow(clippy::too_many_arguments)]
pub fn render_debug_contact_sheet(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    pool: &GpuSplatPool,
    cpu_splats: &[SplatGpu],
    camera: &OrbitCamera,
    base_settings: &RenderSettings,
    preset: DebugSheetPreset,
    tile_w: u32,
    tile_h: u32,
    elapsed_time: f32,
    out_path: &Path,
) -> Result<(u32, u32, Vec<String>), String> {
    let tile_w = tile_w.max(64);
    let tile_h = tile_h.max(64);
    let mut base = base_settings.clone();
    base.debug_view = DebugView::Final;
    base.debug_config.compare_mode = crate::settings::DebugCompareMode::Single;

    renderer.ensure_virtual_size(device, tile_w, tile_h, base.pixel_scale);
    let (rw, rh, final_rgba) = renderer.render_frame_to_rgba8(
        device,
        queue,
        pool,
        cpu_splats,
        camera,
        &base,
        elapsed_time,
        base.pixel_scale,
    );

    let cols = 3u32;
    let rows = 3u32;
    let gap = 2u32;
    let sheet_w = rw * cols + gap * (cols - 1);
    let sheet_h = rh * rows + gap * (rows - 1);
    let mut sheet = vec![34u8; (sheet_w * sheet_h * 4) as usize];
    for a in sheet.iter_mut().skip(3).step_by(4) {
        *a = 255;
    }

    let views = preset.views();
    let mut view_names = Vec::with_capacity(views.len());
    for (idx, view) in views.iter().copied().enumerate() {
        view_names.push(view.short_label().to_string());
        let (ew, eh, rgba) = if view == DebugView::Final {
            (rw, rh, final_rgba.clone())
        } else {
            renderer.render_retained_debug_rgba8(device, queue, &base, view, base.pixel_scale)
        };
        let ox = (idx as u32 % cols) * (rw + gap);
        let oy = (idx as u32 / cols) * (rh + gap);
        let copy_w = ew.min(rw);
        let copy_h = eh.min(rh);
        for y in 0..copy_h {
            let src = (y * ew * 4) as usize;
            let dst = (((oy + y) * sheet_w + ox) * 4) as usize;
            let len = (copy_w * 4) as usize;
            sheet[dst..dst + len].copy_from_slice(&rgba[src..src + len]);
        }
        stamp_tile_label(
            &mut sheet,
            sheet_w,
            sheet_h,
            ox,
            oy,
            rw,
            view.short_label(),
        );
    }

    save_rgba8_png(out_path, sheet_w, sheet_h, &sheet)?;
    Ok((sheet_w, sheet_h, view_names))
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::palette::builtin_palettes;
    use engine_gpu::context::GpuContext;
    use engine_splat::baker::{bake_scene_script, preset_floating_island};

    #[test]
    fn diff_png_files_identical_passes_and_altered_fails() {
        let dir = std::env::temp_dir().join(format!(
            "splax_obs_diff_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (w, h) = (16u32, 16u32);
        let mut base_px = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                base_px[i] = (x * 16) as u8;
                base_px[i + 1] = (y * 16) as u8;
                base_px[i + 2] = 96;
                base_px[i + 3] = 255;
            }
        }
        let mut altered_px = base_px.clone();
        for y in 4..12 {
            for x in 4..12 {
                let i = ((y * w + x) * 4) as usize;
                altered_px[i] = 255;
                altered_px[i + 1] = 0;
                altered_px[i + 2] = 0;
            }
        }

        let base_path = dir.join("base.png");
        let same_path = dir.join("same.png");
        let alt_path = dir.join("altered.png");
        let heatmap_path = dir.join("heatmap.png");

        save_rgba8_png(&base_path, w, h, &base_px).unwrap();
        save_rgba8_png(&same_path, w, h, &base_px).unwrap();
        save_rgba8_png(&alt_path, w, h, &altered_px).unwrap();

        let rep_same = diff_png_files(&base_path, &same_path, None, 0.001, 0.1).unwrap();
        assert!(rep_same.passed, "Identical images must pass diff threshold");
        assert!(rep_same.rmse < 1e-6, "Identical RMSE must be ~0 (got {})", rep_same.rmse);
        assert_eq!(rep_same.changed_pixels, 0);
        assert_eq!(rep_same.max_channel_delta, 0);
        assert!(rep_same.bbox_changed.is_none());
        assert!(rep_same.psnr_db >= 99.0);

        let rep_alt =
            diff_png_files(&base_path, &alt_path, Some(&heatmap_path), 0.01, 1.0).unwrap();
        assert!(!rep_alt.passed, "Altered image must fail strict threshold");
        assert!(rep_alt.rmse > 0.05, "Expected significant RMSE (got {})", rep_alt.rmse);
        assert!(rep_alt.changed_pixels > 0);
        assert!(rep_alt.max_channel_delta > 100);
        assert!(rep_alt.bbox_changed.is_some());
        assert!(heatmap_path.exists(), "Diff heatmap PNG must be written");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_render_turnaround_contact_sheet_and_diagnostic_passes() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let dir = std::env::temp_dir().join(format!(
            "splax_obs_gpu_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 2;

        let world = bake_scene_script(&preset_floating_island(), Some(0.18));
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            128,
            96,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let sheet_path = dir.join("turnaround.png");
        let (sw, sh) = render_turnaround_contact_sheet(
            &gpu.device,
            &gpu.queue,
            &mut renderer,
            &pool,
            &world.splats,
            &camera,
            &settings,
            4,
            2,
            128,
            96,
            0.0,
            &sheet_path,
        )
        .expect("render_turnaround_contact_sheet");
        assert_eq!((sw, sh), (256, 192));
        assert!(sheet_path.exists());
        let sheet_img = image::open(&sheet_path).unwrap().to_rgba8();
        assert_eq!(sheet_img.dimensions(), (256, 192));
        let lit_sheet = sheet_img
            .pixels()
            .filter(|p| p[0] > 10 || p[1] > 10 || p[2] > 10)
            .count();
        assert!(lit_sheet > 100, "Turnaround contact sheet must be non-black");

        let diag_dir = dir.join("diag");
        let written = render_diagnostic_passes(
            &gpu.device,
            &gpu.queue,
            &mut renderer,
            &pool,
            &world.splats,
            &camera,
            &settings,
            128,
            96,
            0.0,
            &diag_dir,
        )
        .expect("render_diagnostic_passes");
        assert_eq!(written.len(), 5, "Expected final, normals, depth, kind, quad_debug PNGs");
        for name in ["final.png", "normals.png", "depth.png", "kind.png", "quad_debug.png"] {
            let p = diag_dir.join(name);
            assert!(p.exists(), "Diagnostic pass {} must exist", p.display());
        }
        let quad_img = image::open(diag_dir.join("quad_debug.png")).unwrap().to_rgba8();
        assert_eq!(quad_img.dimensions(), (256, 192));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agentic_triptych_and_render_health_analysis_work_deterministically() {
        let dir = std::env::temp_dir().join("splax_agent_inspect_test");
        let _ = std::fs::create_dir_all(&dir);
        let a_path = dir.join("before.png");
        let b_path = dir.join("after.png");
        let tri_path = dir.join("triptych.png");

        let w = 64u32;
        let h = 48u32;
        let mut a = vec![80u8; (w * h * 4) as usize];
        let mut b = vec![80u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            a[i * 4 + 3] = 255;
            b[i * 4 + 3] = 255;
            if i % 5 == 0 {
                b[i * 4] = 220;
            }
        }
        save_rgba8_png(&a_path, w, h, &a).unwrap();
        save_rgba8_png(&b_path, w, h, &b).unwrap();

        let (tw, th, diff) = compose_before_after_diff_triptych(&a_path, &b_path, &tri_path).unwrap();
        assert_eq!((tw, th), (w * 3 + 4, h));
        assert!(tri_path.exists());
        assert!(diff.changed_pixels > 0 && diff.rmse > 0.0);

        let health = analyze_rgba_render_health(w, h, &b, Some(&a));
        assert!(health.healthy);
        assert!(health.mean_luma > 0.1 && health.mean_luma < 0.9);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ============================================================================
// Agentic Read-Only Visual Inspection Toolkit (`arXiv:2611.01860v1` VIGA / Seek-CAD / FirePlace)
// ============================================================================

/// Read-only 2x2 labeled multiview contact sheet (`FRONT`, `RIGHT`, `TOP`, `ISO`) framed tightly
/// around `target_min..=target_max` without mutating the scene's `MainCamera`.
#[allow(clippy::too_many_arguments)]
pub fn render_labeled_multiview_sheet(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    pool: &GpuSplatPool,
    cpu_splats: &[SplatGpu],
    target_min: glam::Vec3,
    target_max: glam::Vec3,
    subject_label: &str,
    settings: &RenderSettings,
    tile_w: u32,
    tile_h: u32,
    elapsed_time: f32,
    out_path: &Path,
) -> Result<(u32, u32), String> {
    let tile_w = tile_w.max(96);
    let tile_h = tile_h.max(96);
    let mut s = settings.clone();
    s.debug_view = DebugView::Final;
    s.debug_config.compare_mode = crate::settings::DebugCompareMode::Single;

    renderer.ensure_virtual_size(device, tile_w, tile_h, s.pixel_scale);
    let (vw, vh) = renderer.virtual_size();
    let cell_w = vw * s.pixel_scale.max(1);
    let cell_h = vh * s.pixel_scale.max(1);

    let center = (target_min + target_max) * 0.5;
    let ext = (target_max - target_min).max(glam::Vec3::splat(0.25));
    let radius = (ext.length() * 0.5).max(0.25);
    let dist = (radius * 2.55).clamp(0.8, 180.0);

    let dim_tag = format!("{} {:.1}X{:.1}X{:.1}M", subject_label, ext.x, ext.y, ext.z);
    let views: [(&str, f32, f32); 4] = [
        ("FRONT", 0.0, 0.12),
        ("RIGHT", std::f32::consts::FRAC_PI_2, 0.12),
        ("TOP", 0.0, 1.38),
        (&dim_tag, 0.72, 0.42),
    ];

    let gap = 2u32;
    let sheet_w = cell_w * 2 + gap;
    let sheet_h = cell_h * 2 + gap;
    let mut sheet = vec![28u8; (sheet_w * sheet_h * 4) as usize];
    for a in sheet.iter_mut().skip(3).step_by(4) {
        *a = 255;
    }

    let cameras: Vec<OrbitCamera> = views
        .iter()
        .map(|&(_label, yaw, pitch)| OrbitCamera {
            target: center,
            yaw,
            pitch,
            roll_rad: 0.0,
            distance: dist,
            fov_y_deg: 40.0,
            ortho_half_height: radius * 1.25,
            near: (dist * 0.01).clamp(0.05, 0.5),
            far: (dist * 8.0).max(200.0),
            projection: engine_core::camera::ProjectionMode::Perspective,
            pixel_snap: false,
            auto_turntable: false,
            turntable_speed: 0.0,
        })
        .collect();
    let (rw, rh, frames) = renderer.render_multiview_frames_to_rgba8(
        device,
        queue,
        pool,
        cpu_splats,
        &cameras,
        &s,
        elapsed_time,
        s.pixel_scale,
    );

    for (idx, ((label, _yaw, _pitch), rgba)) in views.iter().zip(frames.iter()).enumerate() {
        let col = (idx as u32) % 2;
        let row = (idx as u32) / 2;
        let ox = col * (cell_w + gap);
        let oy = row * (cell_h + gap);
        let copy_w = rw.min(cell_w);
        let copy_h = rh.min(cell_h);
        for y in 0..copy_h {
            let src = (y * rw * 4) as usize;
            let dst = (((oy + y) * sheet_w + ox) * 4) as usize;
            sheet[dst..dst + (copy_w * 4) as usize].copy_from_slice(&rgba[src..src + (copy_w * 4) as usize]);
        }
        stamp_tile_label(&mut sheet, sheet_w, sheet_h, ox, oy, cell_w, label);
    }

    save_rgba8_png(out_path, sheet_w, sheet_h, &sheet)?;
    Ok((sheet_w, sheet_h))
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntityIdLegendEntry {
    pub id: u64,
    pub name: String,
    pub color_hex: String,
    pub world_center: [f32; 3],
    pub world_size: [f32; 3],
    pub screen_xy: Option<[u32; 2]>,
}

/// Render a FirePlace-inspired color-coded Entity-ID labeled visual grounding PNG + JSON legend.
/// Stamped `#ID` badges appear directly at each visible entity's projected centroid on the rendered frame.
#[allow(clippy::too_many_arguments)]
pub fn render_entity_id_overlay_map(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    pool: &GpuSplatPool,
    cpu_splats: &[SplatGpu],
    camera: &OrbitCamera,
    settings: &RenderSettings,
    entities: &[(u64, String, glam::Vec3, glam::Vec3)],
    width: u32,
    height: u32,
    elapsed_time: f32,
    out_path: &Path,
) -> Result<(u32, u32, Vec<EntityIdLegendEntry>), String> {
    let mut s = settings.clone();
    s.debug_view = DebugView::Final;
    s.debug_config.compare_mode = crate::settings::DebugCompareMode::Single;
    renderer.ensure_virtual_size(device, width.max(128), height.max(96), s.pixel_scale);
    let (rw, rh, mut rgba) = renderer.render_frame_to_rgba8(
        device,
        queue,
        pool,
        cpu_splats,
        camera,
        &s,
        elapsed_time,
        s.pixel_scale,
    );

    let mut legend = Vec::with_capacity(entities.len());
    for &(id, ref name, bmin, bmax) in entities {
        let center = (bmin + bmax) * 0.5;
        let size = (bmax - bmin).max(glam::Vec3::ZERO);
        let hue_hash = id.wrapping_mul(2_654_435_761) & 0xFFFFFF;
        let r = ((hue_hash >> 16) & 0xFF) as u8 | 0x48;
        let g = ((hue_hash >> 8) & 0xFF) as u8 | 0x48;
        let b = (hue_hash & 0xFF) as u8 | 0x48;
        let screen_xy = if let Some((uv, _depth)) = camera.world_to_screen_uv(center, rw, rh) {
            if uv.x >= 0.01 && uv.x <= 0.99 && uv.y >= 0.01 && uv.y <= 0.99 {
                let px = ((uv.x * rw as f32).round() as u32).min(rw.saturating_sub(1));
                let py = ((uv.y * rh as f32).round() as u32).min(rh.saturating_sub(1));
                let tag = format!("#{id}");
                let bx = px.saturating_sub(14).min(rw.saturating_sub(36));
                let by = py.saturating_sub(8).min(rh.saturating_sub(18));
                // Draw crisp entity-colored marker swatch immediately to the left of the #ID label
                let sx0 = bx.saturating_sub(6);
                let sy0 = by + 4;
                for dy in 0..10u32 {
                    for dx in 0..6u32 {
                        let gx = sx0 + dx;
                        let gy = sy0 + dy;
                        if gx < rw && gy < rh {
                            let idx = ((gy * rw + gx) * 4) as usize;
                            rgba[idx] = r;
                            rgba[idx + 1] = g;
                            rgba[idx + 2] = b;
                            rgba[idx + 3] = 255;
                        }
                    }
                }
                stamp_tile_label(&mut rgba, rw, rh, bx, by, rw.saturating_sub(bx).max(36), &tag);
                Some([px, py])
            } else {
                None
            }
        } else {
            None
        };
        legend.push(EntityIdLegendEntry {
            id,
            name: name.clone(),
            color_hex: format!("#{r:02X}{g:02X}{b:02X}"),
            world_center: center.to_array(),
            world_size: size.to_array(),
            screen_xy,
        });
    }

    save_rgba8_png(out_path, rw, rh, &rgba)?;
    Ok((rw, rh, legend))
}

/// Stitch `before_path` | `after_path` | amplified `DIFF` into one labeled 3-panel comparison PNG.
pub fn compose_before_after_diff_triptych(
    before_path: &Path,
    after_path: &Path,
    out_path: &Path,
) -> Result<(u32, u32, DiffReport), String> {
    let img_a = image::open(before_path)
        .map_err(|e| format!("Failed reading '{}': {e}", before_path.display()))?
        .to_rgba8();
    let img_b = image::open(after_path)
        .map_err(|e| format!("Failed reading '{}': {e}", after_path.display()))?
        .to_rgba8();
    let (w, h) = img_a.dimensions();
    let img_b = if img_b.dimensions() != (w, h) {
        image::imageops::resize(&img_b, w, h, image::imageops::FilterType::Nearest)
    } else {
        img_b
    };

    let raw_a = img_a.as_raw();
    let raw_b = img_b.as_raw();
    let total = (w as u64) * (h as u64);
    let mut sum_sq = 0.0f64;
    let mut max_delta = 0u8;
    let mut changed = 0u64;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut diff_buf = vec![0u8; (w * h * 4) as usize];

    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let dr = raw_a[idx].abs_diff(raw_b[idx]);
            let dg = raw_a[idx + 1].abs_diff(raw_b[idx + 1]);
            let db = raw_a[idx + 2].abs_diff(raw_b[idx + 2]);
            let dm = dr.max(dg).max(db);
            max_delta = max_delta.max(dm);
            if dm > 2 {
                changed += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            sum_sq += ((dr as f64 / 255.0).powi(2)
                + (dg as f64 / 255.0).powi(2)
                + (db as f64 / 255.0).powi(2))
                / 3.0;
            diff_buf[idx] = dr.saturating_mul(4);
            diff_buf[idx + 1] = dg.saturating_mul(4);
            diff_buf[idx + 2] = db.saturating_mul(4);
            diff_buf[idx + 3] = 255;
        }
    }

    let rmse = (sum_sq / total.max(1) as f64).sqrt();
    let psnr_db = if rmse > 1e-9 {
        20.0 * (1.0 / rmse).log10()
    } else {
        99.0
    };
    let report = DiffReport {
        width: w,
        height: h,
        rmse,
        psnr_db,
        max_channel_delta: max_delta,
        changed_pixels: changed,
        total_pixels: total,
        changed_pct: 100.0 * changed as f64 / total.max(1) as f64,
        bbox_changed: if changed > 0 {
            Some([min_x, min_y, max_x, max_y])
        } else {
            None
        },
        passed: true,
    };

    let gap = 2u32;
    let sw = w * 3 + gap * 2;
    let sh = h;
    let mut sheet = vec![28u8; (sw * sh * 4) as usize];
    for a in sheet.iter_mut().skip(3).step_by(4) {
        *a = 255;
    }
    let diff_tag = format!("DIFF RMSE {:.3}", rmse);
    let panels: [(&[u8], &str); 3] = [
        (raw_a, "BEFORE"),
        (raw_b, "AFTER"),
        (&diff_buf, &diff_tag),
    ];
    for (pi, (src, label)) in panels.iter().enumerate() {
        let ox = (pi as u32) * (w + gap);
        for y in 0..h {
            let s_off = (y * w * 4) as usize;
            let d_off = ((y * sw + ox) * 4) as usize;
            sheet[d_off..d_off + (w * 4) as usize].copy_from_slice(&src[s_off..s_off + (w * 4) as usize]);
        }
        stamp_tile_label(&mut sheet, sw, sh, ox, 0, w, label);
    }

    save_rgba8_png(out_path, sw, sh, &sheet)?;
    Ok((sw, sh, report))
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RenderHealthReport {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f32,
    pub overexposed_pct: f32,
    pub underexposed_pct: f32,
    pub nan_alert_pixels: u64,
    pub healthy: bool,
    pub diagnosis: String,
}

/// Evaluate rendered frame exposure & optional `NanInfDetector` buffer for visual sanity checks.
pub fn analyze_rgba_render_health(
    width: u32,
    height: u32,
    final_rgba: &[u8],
    nan_detector_rgba: Option<&[u8]>,
) -> RenderHealthReport {
    let total = ((width as u64) * (height as u64)).max(1);
    let mut luma_sum = 0.0f64;
    let mut over = 0u64;
    let mut under = 0u64;
    for px in final_rgba.chunks_exact(4) {
        let luma = (0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64) / 255.0;
        luma_sum += luma;
        if px[0] >= 252 && px[1] >= 252 && px[2] >= 252 {
            over += 1;
        }
        if luma < 0.02 {
            under += 1;
        }
    }
    let mut nan_px = 0u64;
    if let Some(nan_buf) = nan_detector_rgba {
        // NanInfDetector highlights NaN/Inf in bright magenta (R>220, G<40, B>220)
        for px in nan_buf.chunks_exact(4) {
            if px[0] > 220 && px[1] < 40 && px[2] > 220 {
                nan_px += 1;
            }
        }
    }
    let mean_luma = (luma_sum / total as f64) as f32;
    let overexposed_pct = (100.0 * over as f64 / total as f64) as f32;
    let underexposed_pct = (100.0 * under as f64 / total as f64) as f32;
    let healthy = nan_px == 0 && mean_luma > 0.03 && mean_luma < 0.96 && overexposed_pct < 35.0;
    let diagnosis = if healthy {
        format!("Render healthy (mean_luma={mean_luma:.2}, over={overexposed_pct:.1}%, nan=0)")
    } else if nan_px > 0 {
        format!("FAIL: {nan_px} NaN/Inf pixels detected in frame!")
    } else if mean_luma <= 0.03 {
        format!("FAIL: Frame appears black/underexposed (mean_luma={mean_luma:.3})")
    } else {
        format!("WARN: Frame overexposed (mean_luma={mean_luma:.2}, over={overexposed_pct:.1}%)")
    };
    RenderHealthReport {
        width,
        height,
        mean_luma,
        overexposed_pct,
        underexposed_pct,
        nan_alert_pixels: nan_px,
        healthy,
        diagnosis,
    }
}

// ── Film + Game Cinematic Lighting QC & Color Script Statistical Analyzers ───

/// Style-agnostic Film + Game Lighting QC configuration (zero hardcoded Mood Presets).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct LightingQcConfig {
    /// Maximum active (enabled) lights before flagging a game performance error.
    pub max_enabled_lights: usize,
    /// Maximum shadow-casting lights before flagging a game performance error.
    pub max_shadow_casters: usize,
    /// Maximum % of viewport pixels in high Froxel LightComplexity (orange/red) before error.
    pub max_light_complexity_hotspot_pct: f32,
    /// Safety cap for extreme blown-white frames (generous so legitimate high-contrast art passes).
    pub max_extreme_clip_pct: f32,
    /// Minimum luminance contrast between Hero entity and surrounding background ring for readability advisory.
    pub min_hero_luma_contrast: f32,
    /// Optional focus/hero entity names to audit for Gameplay Subject-Background Separation.
    pub hero_entities: Vec<String>,
    /// Optional approved Color Script PNG path for reference-driven statistical drift advisory.
    pub color_script_path: Option<String>,
    /// Require all temporary `splax_lookdev_probe` spheres to be removed before delivery.
    pub require_lookdev_removed: bool,
}

impl Default for LightingQcConfig {
    fn default() -> Self {
        Self {
            max_enabled_lights: 32,
            max_shadow_casters: 6,
            max_light_complexity_hotspot_pct: 18.0,
            max_extreme_clip_pct: 45.0,
            min_hero_luma_contrast: 0.08,
            hero_entities: Vec::new(),
            color_script_path: None,
            require_lookdev_removed: false,
        }
    }
}

/// Physical calibration readings sampled directly from the 18% Matte Grey Ball & Chrome Ball.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GreyBallCalibrationMetrics {
    pub grey_ball_detected: bool,
    pub lit_p90_luma: f32,
    pub shadow_p10_luma: f32,
    pub key_to_fill_ratio: f32,
    pub lit_clipped_pct: f32,
    pub lit_clipped: bool,
    pub chrome_ball_detected: bool,
    pub chrome_mean_luma: f32,
    pub summary: String,
}

/// Screen-space Hero / Subject-Background luminance separation readability check.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SubjectSeparationMetric {
    pub entity_id: u64,
    pub entity_name: String,
    pub hero_mean_luma: f32,
    pub ring_mean_luma: f32,
    pub luma_contrast: f32,
    pub readable: bool,
    pub suggestion: String,
}

/// Reference-driven statistical drift comparing rendered frame against approved Color Script PNG.
/// Always advisory (non-blocking) because 3D camera framing need not match 2D concept paintings pixel-for-pixel.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ColorScriptDriftReport {
    pub reference_path: String,
    pub ref_percentiles: [f32; 3],
    pub render_percentiles: [f32; 3],
    pub ref_warm_cool_split: [f32; 2],
    pub render_warm_cool_split: [f32; 2],
    pub luma_hist_l1: f32,
    pub advisory_notes: Vec<String>,
}

/// Deterministic ECS-level Light Rig structural & game-budget audit.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct LightRigStructuralAudit {
    pub enabled_lights: usize,
    pub shadow_casters: usize,
    pub lookdev_probes_present: usize,
    pub has_sky_or_directional: bool,
    pub degenerate_lights: Vec<String>,
    pub overlapping_lights: Vec<String>,
    pub unmotivated_white_lights: Vec<String>,
}

/// Unified Film + Game Lighting QC Report (zero Mood Presets).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LightingQcReport {
    pub passed: bool,
    pub score: f32,
    pub hard_errors: Vec<String>,
    pub warnings: Vec<String>,
    pub advisories: Vec<String>,
    pub render_health: RenderHealthReport,
    pub light_complexity_hotspot_pct: f32,
    pub rig_audit: LightRigStructuralAudit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grey_ball: Option<GreyBallCalibrationMetrics>,
    #[serde(default)]
    pub subject_separations: Vec<SubjectSeparationMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_script_drift: Option<ColorScriptDriftReport>,
    pub summary: String,
}

/// Screen-space bounding rectangle `[x0, y0, x1, y1]` in pixel coordinates for an entity.
#[derive(Clone, Debug)]
pub struct ProjectedEntityRect {
    pub entity_id: u64,
    pub entity_name: String,
    pub rect_px: [u32; 4],
}

fn rgb_luma(r: u8, g: u8, b: u8) -> f32 {
    (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0
}

/// Compute % of pixels in a `DebugView::LightComplexity` heatmap showing heavy orange/red froxel density.
pub fn analyze_light_complexity_heatmap(width: u32, height: u32, rgba: &[u8]) -> f32 {
    let total = ((width as u64) * (height as u64)).max(1);
    let mut hot = 0u64;
    for px in rgba.chunks_exact(4) {
        // LightComplexity maps overloaded clusters to high red + low blue (orange/red/magenta)
        if px[0] >= 210 && px[1] <= 125 && px[2] <= 90 {
            hot += 1;
        }
    }
    (100.0 * hot as f64 / total as f64) as f32
}

/// Sample 18% Matte Grey Ball & Mirror Chrome Ball screen-space projections for objective physical lighting calibration.
pub fn sample_lookdev_balls(
    width: u32,
    height: u32,
    final_rgba: &[u8],
    grey_ball_rect: Option<[u32; 4]>,
    chrome_ball_rect: Option<[u32; 4]>,
) -> Option<GreyBallCalibrationMetrics> {
    if grey_ball_rect.is_none() && chrome_ball_rect.is_none() {
        return None;
    }

    let mut grey_lumas = Vec::new();
    let mut grey_clipped = 0u64;
    if let Some([x0, y0, x1, y1]) = grey_ball_rect {
        let cx = (x0 + x1) as f32 * 0.5;
        let cy = (y0 + y1) as f32 * 0.5;
        let rx = ((x1.saturating_sub(x0)) as f32 * 0.42).max(1.0);
        let ry = ((y1.saturating_sub(y0)) as f32 * 0.42).max(1.0);
        for y in y0.min(height)..y1.min(height) {
            for x in x0.min(width)..x1.min(width) {
                let nx = (x as f32 - cx) / rx;
                let ny = (y as f32 - cy) / ry;
                if nx * nx + ny * ny <= 1.0 {
                    let idx = ((y * width + x) * 4) as usize;
                    if idx + 3 < final_rgba.len() {
                        let (r, g, b) = (final_rgba[idx], final_rgba[idx + 1], final_rgba[idx + 2]);
                        grey_lumas.push(rgb_luma(r, g, b));
                        if r >= 252 && g >= 252 && b >= 252 {
                            grey_clipped += 1;
                        }
                    }
                }
            }
        }
    }

    let grey_ball_detected = !grey_lumas.is_empty();
    let (lit_p90, shadow_p10, ratio, clipped_pct, lit_clipped) = if grey_ball_detected {
        grey_lumas.sort_by(|a, b| a.total_cmp(b));
        let n = grey_lumas.len();
        let p10 = grey_lumas[(n * 10 / 100).min(n - 1)];
        let p90 = grey_lumas[(n * 90 / 100).min(n - 1)];
        let ratio = p90 / p10.max(0.015);
        let c_pct = 100.0 * grey_clipped as f32 / n as f32;
        (p90, p10, ratio, c_pct, c_pct > 15.0)
    } else {
        (0.0, 0.0, 1.0, 0.0, false)
    };

    let mut chrome_sum = 0.0f64;
    let mut chrome_cnt = 0u64;
    if let Some([x0, y0, x1, y1]) = chrome_ball_rect {
        let cx = (x0 + x1) as f32 * 0.5;
        let cy = (y0 + y1) as f32 * 0.5;
        let rx = ((x1.saturating_sub(x0)) as f32 * 0.42).max(1.0);
        let ry = ((y1.saturating_sub(y0)) as f32 * 0.42).max(1.0);
        for y in y0.min(height)..y1.min(height) {
            for x in x0.min(width)..x1.min(width) {
                let nx = (x as f32 - cx) / rx;
                let ny = (y as f32 - cy) / ry;
                if nx * nx + ny * ny <= 1.0 {
                    let idx = ((y * width + x) * 4) as usize;
                    if idx + 3 < final_rgba.len() {
                        chrome_sum += rgb_luma(final_rgba[idx], final_rgba[idx + 1], final_rgba[idx + 2]) as f64;
                        chrome_cnt += 1;
                    }
                }
            }
        }
    }
    let chrome_ball_detected = chrome_cnt > 0;
    let chrome_mean = if chrome_ball_detected {
        (chrome_sum / chrome_cnt as f64) as f32
    } else {
        0.0
    };

    let summary = if lit_clipped {
        format!(
            "FAIL: 18% Grey Ball clipped ({clipped_pct:.1}% white, lit_p90={lit_p90:.2}) — reduce Key intensity or Manual EV100"
        )
    } else if grey_ball_detected {
        format!(
            "18% Grey Ball OK: Key-to-Fill ≈ {ratio:.1}:1 (lit_p90={lit_p90:.2}, shadow_p10={shadow_p10:.2}, chrome={chrome_mean:.2})"
        )
    } else {
        format!("Chrome Ball sampled (mean_luma={chrome_mean:.2})")
    };

    Some(GreyBallCalibrationMetrics {
        grey_ball_detected,
        lit_p90_luma: lit_p90,
        shadow_p10_luma: shadow_p10,
        key_to_fill_ratio: ratio,
        lit_clipped_pct: clipped_pct,
        lit_clipped,
        chrome_ball_detected,
        chrome_mean_luma: chrome_mean,
        summary,
    })
}

/// Measure Hero / Focus entity vs surrounding background ring luminance separation.
pub fn analyze_subject_separation(
    width: u32,
    height: u32,
    final_rgba: &[u8],
    heroes: &[ProjectedEntityRect],
    min_contrast: f32,
) -> Vec<SubjectSeparationMetric> {
    let mut out = Vec::new();
    for h in heroes {
        let [x0, y0, x1, y1] = h.rect_px;
        let bx0 = x0.min(width);
        let by0 = y0.min(height);
        let bx1 = x1.min(width);
        let by1 = y1.min(height);
        if bx1 <= bx0 + 2 || by1 <= by0 + 2 {
            continue;
        }
        let pad_x = ((bx1 - bx0) as f32 * 0.35).max(6.0) as u32;
        let pad_y = ((by1 - by0) as f32 * 0.35).max(6.0) as u32;
        let rx0 = bx0.saturating_sub(pad_x);
        let ry0 = by0.saturating_sub(pad_y);
        let rx1 = (bx1 + pad_x).min(width);
        let ry1 = (by1 + pad_y).min(height);

        let mut hero_sum = 0.0f64;
        let mut hero_cnt = 0u64;
        let mut ring_sum = 0.0f64;
        let mut ring_cnt = 0u64;
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let idx = ((y * width + x) * 4) as usize;
                if idx + 3 >= final_rgba.len() {
                    continue;
                }
                let luma = rgb_luma(final_rgba[idx], final_rgba[idx + 1], final_rgba[idx + 2]) as f64;
                if x >= bx0 && x < bx1 && y >= by0 && y < by1 {
                    hero_sum += luma;
                    hero_cnt += 1;
                } else {
                    ring_sum += luma;
                    ring_cnt += 1;
                }
            }
        }
        if hero_cnt == 0 || ring_cnt == 0 {
            continue;
        }
        let hero_mean = (hero_sum / hero_cnt as f64) as f32;
        let ring_mean = (ring_sum / ring_cnt as f64) as f32;
        let contrast = (hero_mean - ring_mean).abs();
        let readable = contrast >= min_contrast;
        let suggestion = if readable {
            format!(
                "Hero '{}' separates cleanly from background (Δluma={contrast:.2})",
                h.entity_name
            )
        } else {
            format!(
                "Hero '{}' blends into background (hero={hero_mean:.2}, bg={ring_mean:.2}, Δ={contrast:.2} < {min_contrast:.2}) — add LGT_Rim_* kicker or deepen background separation",
                h.entity_name
            )
        };
        out.push(SubjectSeparationMetric {
            entity_id: h.entity_id,
            entity_name: h.entity_name.clone(),
            hero_mean_luma: hero_mean,
            ring_mean_luma: ring_mean,
            luma_contrast: contrast,
            readable,
            suggestion,
        });
    }
    out
}

fn compute_image_fingerprint(rgba: &[u8]) -> ([f32; 3], [f32; 10], [f32; 2]) {
    let mut lumas = Vec::with_capacity(rgba.len() / 4);
    let mut hist = [0u64; 10];
    let mut pixels = Vec::with_capacity(rgba.len() / 4);
    for px in rgba.chunks_exact(4) {
        let l = rgb_luma(px[0], px[1], px[2]);
        lumas.push(l);
        let bin = ((l * 10.0) as usize).min(9);
        hist[bin] += 1;
        pixels.push((l, (px[0] as f32 - px[2] as f32) / 255.0));
    }
    if lumas.is_empty() {
        return ([0.0, 0.0, 0.0], [0.0; 10], [0.0, 0.0]);
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let n = lumas.len();
    let p05 = lumas[(n * 5 / 100).min(n - 1)];
    let p25 = lumas[(n * 25 / 100).min(n - 1)];
    let p50 = lumas[(n * 50 / 100).min(n - 1)];
    let p75 = lumas[(n * 75 / 100).min(n - 1)];
    let p95 = lumas[(n * 95 / 100).min(n - 1)];

    let mut hist_norm = [0.0f32; 10];
    for i in 0..10 {
        hist_norm[i] = hist[i] as f32 / n as f32;
    }

    let (mut dark_rb, mut dark_n) = (0.0f64, 0u64);
    let (mut bright_rb, mut bright_n) = (0.0f64, 0u64);
    for &(l, rb) in &pixels {
        if l <= p25 {
            dark_rb += rb as f64;
            dark_n += 1;
        } else if l >= p75 {
            bright_rb += rb as f64;
            bright_n += 1;
        }
    }
    let dark_temp = if dark_n > 0 { (dark_rb / dark_n as f64) as f32 } else { 0.0 };
    let bright_temp = if bright_n > 0 { (bright_rb / bright_n as f64) as f32 } else { 0.0 };

    ([p05, p50, p95], hist_norm, [dark_temp, bright_temp])
}

/// Compare rendered `final_rgba` against an approved Color Script PNG to produce an advisory statistical drift report.
pub fn analyze_color_script_drift(
    color_script_path: &Path,
    final_rgba: &[u8],
) -> Result<ColorScriptDriftReport, String> {
    let ref_img = image::open(color_script_path)
        .map_err(|e| format!("Failed loading color script '{}': {e}", color_script_path.display()))?
        .to_rgba8();
    let (ref_pcts, ref_hist, ref_wc) = compute_image_fingerprint(ref_img.as_raw());
    let (ren_pcts, ren_hist, ren_wc) = compute_image_fingerprint(final_rgba);

    let mut l1 = 0.0f32;
    for i in 0..10 {
        l1 += (ref_hist[i] - ren_hist[i]).abs();
    }
    let mut notes = Vec::new();
    let mid_delta = ren_pcts[1] - ref_pcts[1];
    if mid_delta.abs() > 0.16 {
        let dir = if mid_delta > 0.0 { "brighter" } else { "darker" };
        notes.push(format!(
            "Midtone p50 is {mid_delta:+.2} ({dir}) vs Color Script (ref={:.2}, render={:.2})",
            ref_pcts[1], ren_pcts[1]
        ));
    }
    let ref_spread = ref_pcts[2] - ref_pcts[0];
    let ren_spread = ren_pcts[2] - ren_pcts[0];
    if (ren_spread - ref_spread).abs() > 0.20 {
        let desc = if ren_spread < ref_spread {
            "flatter/lower contrast"
        } else {
            "higher contrast"
        };
        notes.push(format!(
            "Dynamic value spread is {desc} than Color Script (ref={ref_spread:.2}, render={ren_spread:.2})"
        ));
    }
    if ref_wc[0] < -0.05 && ren_wc[0] > 0.04 {
        notes.push("Color Script has cool shadows (blue-leaning), while render shadows lean warm — consider cooler SkyLight/Shadow tint".into());
    } else if ref_wc[0] > 0.05 && ren_wc[0] < -0.04 {
        notes.push("Color Script has warm shadows, while render shadows lean cool".into());
    }
    if ref_wc[1] > 0.06 && ren_wc[1] < -0.03 {
        notes.push("Color Script has warm highlights, while render highlights lean cool — consider warmer Key Light Kelvin".into());
    }
    if notes.is_empty() {
        notes.push(format!(
            "Luminance & warm-cool balance closely tracks Color Script (hist_L1={l1:.2})"
        ));
    }

    Ok(ColorScriptDriftReport {
        reference_path: color_script_path.display().to_string(),
        ref_percentiles: ref_pcts,
        render_percentiles: ren_pcts,
        ref_warm_cool_split: ref_wc,
        render_warm_cool_split: ren_wc,
        luma_hist_l1: l1,
        advisory_notes: notes,
    })
}

/// Assemble a complete deterministic Film + Game `LightingQcReport` combining Hard Technical Invariants,
/// 18% Grey Ball physical calibration, Hero-Background readability, and advisory Color Script drift.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_lighting_qc(
    width: u32,
    height: u32,
    final_rgba: &[u8],
    nan_rgba: Option<&[u8]>,
    light_complexity_rgba: Option<&[u8]>,
    rig_audit: LightRigStructuralAudit,
    grey_ball_rect: Option<[u32; 4]>,
    chrome_ball_rect: Option<[u32; 4]>,
    hero_rects: &[ProjectedEntityRect],
    cfg: &LightingQcConfig,
) -> LightingQcReport {
    let render_health = analyze_rgba_render_health(width, height, final_rgba, nan_rgba);
    let lc_hotspot = light_complexity_rgba
        .map(|buf| analyze_light_complexity_heatmap(width, height, buf))
        .unwrap_or(0.0);
    let grey_ball = sample_lookdev_balls(width, height, final_rgba, grey_ball_rect, chrome_ball_rect);
    let subject_separations =
        analyze_subject_separation(width, height, final_rgba, hero_rects, cfg.min_hero_luma_contrast);
    let color_script_drift = cfg
        .color_script_path
        .as_deref()
        .map(Path::new)
        .filter(|p| p.exists())
        .and_then(|p| analyze_color_script_drift(p, final_rgba).ok());

    let mut hard_errors = Vec::new();
    let mut warnings = Vec::new();
    let mut advisories = Vec::new();

    // ── Tier 1: Hard Style-Agnostic Technical & Game Performance Invariants ──
    if render_health.nan_alert_pixels > 0 {
        hard_errors.push(format!(
            "NaN/Inf corruption: {} invalid pixel(s) detected — inspect light intensities & fog parameters",
            render_health.nan_alert_pixels
        ));
    }
    if render_health.mean_luma <= 0.015 {
        hard_errors.push(format!(
            "Dead black frame (mean_luma={:.3}) — check enabled lights & Manual EV100 exposure",
            render_health.mean_luma
        ));
    } else if render_health.mean_luma >= 0.97 || render_health.overexposed_pct >= cfg.max_extreme_clip_pct {
        hard_errors.push(format!(
            "Extreme overexposure/whiteout (mean_luma={:.2}, clipped={:.1}% >= {:.1}%)",
            render_health.mean_luma, render_health.overexposed_pct, cfg.max_extreme_clip_pct
        ));
    }

    if rig_audit.enabled_lights > cfg.max_enabled_lights {
        hard_errors.push(format!(
            "Light count budget exceeded: {} enabled lights > max {}",
            rig_audit.enabled_lights, cfg.max_enabled_lights
        ));
    }
    if rig_audit.shadow_casters > cfg.max_shadow_casters {
        hard_errors.push(format!(
            "Shadow-caster budget exceeded: {} shadow-casting lights > max {}",
            rig_audit.shadow_casters, cfg.max_shadow_casters
        ));
    }
    if lc_hotspot > cfg.max_light_complexity_hotspot_pct {
        hard_errors.push(format!(
            "Froxel LightComplexity hotspot {:.1}% exceeds game budget {:.1}% — reduce overlapping light radii",
            lc_hotspot, cfg.max_light_complexity_hotspot_pct
        ));
    }
    for deg in &rig_audit.degenerate_lights {
        hard_errors.push(format!("Degenerate light parameter: {deg}"));
    }
    if cfg.require_lookdev_removed && rig_audit.lookdev_probes_present > 0 {
        hard_errors.push(format!(
            "{} temporary Lookdev calibration sphere(s) (`splax_lookdev_probe`) still in scene — remove before delivery",
            rig_audit.lookdev_probes_present
        ));
    }

    // ── Tier 2: 18% Grey Ball Physical Calibration & Game Readability ──
    if let Some(ref gb) = grey_ball {
        if gb.lit_clipped {
            hard_errors.push(gb.summary.clone());
        } else {
            advisories.push(gb.summary.clone());
        }
        if gb.chrome_ball_detected && gb.chrome_mean_luma < 0.02 {
            warnings.push("Lookdev Chrome Ball is nearly black — verify SkyLight / IBL is enabled".into());
        }
    }
    for dup in &rig_audit.overlapping_lights {
        warnings.push(format!("Coincident overlapping lights: {dup}"));
    }
    if !rig_audit.unmotivated_white_lights.is_empty() {
        advisories.push(format!(
            "Pure [1,1,1] neutral white lights detected ({}) — consider Kelvin color temperature contrast",
            rig_audit.unmotivated_white_lights.join(", ")
        ));
    }
    for sep in &subject_separations {
        if !sep.readable {
            warnings.push(sep.suggestion.clone());
        } else {
            advisories.push(sep.suggestion.clone());
        }
    }
    if let Some(ref drift) = color_script_drift {
        for n in &drift.advisory_notes {
            advisories.push(format!("[ColorScript] {n}"));
        }
    }

    let passed = hard_errors.is_empty();
    let score = (100.0 - (hard_errors.len() as f32 * 25.0) - (warnings.len() as f32 * 6.0))
        .clamp(0.0, 100.0);
    let summary = if passed {
        format!(
            "Lighting QC PASSED (score={score:.0}/100, lights={}, shadows={}, lc_hot={lc_hotspot:.1}%, warnings={})",
            rig_audit.enabled_lights,
            rig_audit.shadow_casters,
            warnings.len()
        )
    } else {
        format!(
            "Lighting QC FAILED ({} hard error(s), score={score:.0}/100): {}",
            hard_errors.len(),
            hard_errors.first().map(String::as_str).unwrap_or("")
        )
    };

    LightingQcReport {
        passed,
        score,
        hard_errors,
        warnings,
        advisories,
        render_health,
        light_complexity_hotspot_pct: lc_hotspot,
        rig_audit,
        grey_ball,
        subject_separations,
        color_script_drift,
        summary,
    }
}

#[cfg(test)]
mod lighting_qc_tests {
    use super::*;

    #[test]
    fn lighting_qc_samples_grey_ball_ratio_hero_separation_and_color_script_drift() {
        let (w, h) = (64u32, 64u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        // Background mid-dark blue-grey (luma ~0.18)
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 35;
            px[1] = 45;
            px[2] = 65;
            px[3] = 255;
        }
        // Paint a synthetic 18% Grey Ball at [4..24, 4..24] with left lit (~160) & right shadow (~40) -> ratio ~4:1
        for y in 4..24 {
            for x in 4..24 {
                let idx = ((y * w + x) * 4) as usize;
                let v = if x < 14 { 165 } else { 42 };
                rgba[idx] = v;
                rgba[idx + 1] = v;
                rgba[idx + 2] = v;
            }
        }
        // Paint a bright Hero at [36..52, 20..44] (luma ~0.78 -> strong separation from ~0.18 background)
        for y in 20..44 {
            for x in 36..52 {
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = 215;
                rgba[idx + 1] = 190;
                rgba[idx + 2] = 160;
            }
        }

        let rig = LightRigStructuralAudit {
            enabled_lights: 4,
            shadow_casters: 2,
            lookdev_probes_present: 1,
            has_sky_or_directional: true,
            ..Default::default()
        };
        let heroes = vec![ProjectedEntityRect {
            entity_id: 7,
            entity_name: "HeroArch".into(),
            rect_px: [36, 20, 52, 44],
        }];
        let rep = evaluate_lighting_qc(
            w,
            h,
            &rgba,
            None,
            None,
            rig.clone(),
            Some([4, 4, 24, 24]),
            None,
            &heroes,
            &LightingQcConfig::default(),
        );
        assert!(rep.passed, "Expected passing lighting QC: {}", rep.summary);
        let gb = rep.grey_ball.expect("grey ball sampled");
        assert!(gb.grey_ball_detected);
        assert!(!gb.lit_clipped);
        assert!(gb.key_to_fill_ratio > 2.5 && gb.key_to_fill_ratio < 5.5);
        assert_eq!(rep.subject_separations.len(), 1);
        assert!(rep.subject_separations[0].readable);

        // Require lookdev removed -> MUST fail hard error when probe still present
        let strict_cfg = LightingQcConfig {
            require_lookdev_removed: true,
            ..Default::default()
        };
        let rep_delivery = evaluate_lighting_qc(
            w,
            h,
            &rgba,
            None,
            None,
            rig,
            Some([4, 4, 24, 24]),
            None,
            &heroes,
            &strict_cfg,
        );
        assert!(!rep_delivery.passed, "Must block delivery while Lookdev probes remain");
    }
}

// ============================================================================
// Phase 4: Broadcast/DI 2x2 Video Scopes & Style-Agnostic Color Grading QC
// ============================================================================

/// Objective numerical telemetry extracted alongside the 2x2 DI Video Scopes sheet.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ColorScopesTelemetry {
    pub mean_luma: f32,
    pub luma_p02: f32,
    pub luma_p50: f32,
    pub luma_p98: f32,
    pub dynamic_range_span: f32,
    pub rgb_shadow_balance: [f32; 3],
    pub rgb_midtone_balance: [f32; 3],
    pub rgb_highlight_balance: [f32; 3],
    pub shadow_cast_delta: f32,
    pub midtone_cast_delta: f32,
    pub highlight_cast_delta: f32,
    pub red_clip_pct: f32,
    pub green_clip_pct: f32,
    pub blue_clip_pct: f32,
    pub max_channel_clip_pct: f32,
    pub crushed_black_pct: f32,
    pub mean_chroma: f32,
    pub high_sat_pct: f32,
}

/// Configuration for deterministic style-agnostic DI Color Grading QC (zero Mood Presets).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ColorGradingQcConfig {
    /// Maximum allowed single-channel RGB clipping percentage (`>= 254/255`) before hard fail (default `18.0%`).
    pub max_channel_clip_pct: f32,
    /// Minimum required luminance dynamic range span (`p98 - p02`) before flagging collapsed/dead frame (default `0.08`).
    pub min_dynamic_range_span: f32,
    /// Advisory warning threshold for Vectorscope pixels exceeding 75% Rec.709 chroma radius (default `12.0%`).
    pub warn_high_sat_pct: f32,
    /// Optional reference movie still PNG path for non-blocking 3-band color/contrast drift telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_still_path: Option<String>,
}

impl Default for ColorGradingQcConfig {
    fn default() -> Self {
        Self {
            max_channel_clip_pct: 18.0,
            min_dynamic_range_span: 0.08,
            warn_high_sat_pct: 12.0,
            ref_still_path: None,
        }
    }
}

/// Unified DI Color Grading QC Report.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ColorGradingQcReport {
    pub passed: bool,
    pub score: f32,
    pub hard_errors: Vec<String>,
    pub warnings: Vec<String>,
    pub advisories: Vec<String>,
    pub render_health: RenderHealthReport,
    pub scopes: ColorScopesTelemetry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_still_drift: Option<ColorScriptDriftReport>,
    pub summary: String,
}

/// Compute broadcast/DI Video Scopes telemetry from an sRGB RGBA8 frame.
pub fn compute_color_scopes_telemetry(width: u32, height: u32, rgba: &[u8]) -> ColorScopesTelemetry {
    let pixel_count = ((width as usize) * (height as usize)).min(rgba.len() / 4);
    if pixel_count == 0 {
        return ColorScopesTelemetry::default();
    }
    let mut lumas = Vec::with_capacity(pixel_count);
    let mut luma_sum = 0.0f64;
    let mut sh_rgb = [0.0f64; 3];
    let mut sh_n = 0u64;
    let mut mid_rgb = [0.0f64; 3];
    let mut mid_n = 0u64;
    let mut hi_rgb = [0.0f64; 3];
    let mut hi_n = 0u64;
    let mut r_clip = 0u64;
    let mut g_clip = 0u64;
    let mut b_clip = 0u64;
    let mut crushed = 0u64;
    let mut chroma_sum = 0.0f64;
    let mut high_sat = 0u64;

    for px in rgba.chunks_exact(4).take(pixel_count) {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lumas.push(y);
        luma_sum += y as f64;

        if y < 0.25 {
            sh_rgb[0] += r as f64;
            sh_rgb[1] += g as f64;
            sh_rgb[2] += b as f64;
            sh_n += 1;
        } else if y <= 0.75 {
            mid_rgb[0] += r as f64;
            mid_rgb[1] += g as f64;
            mid_rgb[2] += b as f64;
            mid_n += 1;
        } else {
            hi_rgb[0] += r as f64;
            hi_rgb[1] += g as f64;
            hi_rgb[2] += b as f64;
            hi_n += 1;
        }

        if px[0] >= 254 { r_clip += 1; }
        if px[1] >= 254 { g_clip += 1; }
        if px[2] >= 254 { b_clip += 1; }
        if px[0] <= 2 && px[1] <= 2 && px[2] <= 2 {
            crushed += 1;
        }

        // Rec.709 Cb/Cr chroma coordinates in [-0.5, 0.5]
        let cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
        let cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
        let chroma = (cb * cb + cr * cr).sqrt();
        chroma_sum += chroma as f64;
        // 75% Rec.709 saturation circle ≈ 0.385 radius in Cb/Cr
        if chroma > 0.385 {
            high_sat += 1;
        }
    }

    lumas.sort_by(|a, b| a.total_cmp(b));
    let n = lumas.len();
    let p02 = lumas[(n * 2 / 100).min(n - 1)];
    let p50 = lumas[(n * 50 / 100).min(n - 1)];
    let p98 = lumas[(n * 98 / 100).min(n - 1)];

    let avg3 = |acc: [f64; 3], cnt: u64| -> [f32; 3] {
        if cnt == 0 {
            [0.0, 0.0, 0.0]
        } else {
            let d = cnt as f64;
            [(acc[0] / d) as f32, (acc[1] / d) as f32, (acc[2] / d) as f32]
        }
    };
    let cast_delta = |rgb: [f32; 3]| -> f32 {
        let hi = rgb[0].max(rgb[1]).max(rgb[2]);
        let lo = rgb[0].min(rgb[1]).min(rgb[2]);
        hi - lo
    };

    let rgb_shadow_balance = avg3(sh_rgb, sh_n);
    let rgb_midtone_balance = avg3(mid_rgb, mid_n);
    let rgb_highlight_balance = avg3(hi_rgb, hi_n);

    let inv_n = 100.0 / (pixel_count as f64);
    let red_clip_pct = (r_clip as f64 * inv_n) as f32;
    let green_clip_pct = (g_clip as f64 * inv_n) as f32;
    let blue_clip_pct = (b_clip as f64 * inv_n) as f32;

    ColorScopesTelemetry {
        mean_luma: (luma_sum / pixel_count as f64) as f32,
        luma_p02: p02,
        luma_p50: p50,
        luma_p98: p98,
        dynamic_range_span: (p98 - p02).max(0.0),
        rgb_shadow_balance,
        rgb_midtone_balance,
        rgb_highlight_balance,
        shadow_cast_delta: cast_delta(rgb_shadow_balance),
        midtone_cast_delta: cast_delta(rgb_midtone_balance),
        highlight_cast_delta: cast_delta(rgb_highlight_balance),
        red_clip_pct,
        green_clip_pct,
        blue_clip_pct,
        max_channel_clip_pct: red_clip_pct.max(green_clip_pct).max(blue_clip_pct),
        crushed_black_pct: (crushed as f64 * inv_n) as f32,
        mean_chroma: (chroma_sum / pixel_count as f64) as f32,
        high_sat_pct: (high_sat as f64 * inv_n) as f32,
    }
}

fn scope_blend_px(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, rgb: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = ((y as u32 * w + x as u32) * 4) as usize;
    let a = alpha.clamp(0.0, 1.0);
    for c in 0..3 {
        let dst = buf[idx + c] as f32;
        let out = (dst * (1.0 - a) + rgb[c] as f32 * a).clamp(0.0, 255.0);
        buf[idx + c] = out as u8;
    }
    buf[idx + 3] = 255;
}

fn scope_add_px(buf: &mut [u8], w: u32, h: u32, x: u32, y: u32, add_r: u32, add_g: u32, add_b: u32) {
    if x >= w || y >= h {
        return;
    }
    let idx = ((y * w + x) * 4) as usize;
    buf[idx] = (buf[idx] as u32 + add_r).min(255) as u8;
    buf[idx + 1] = (buf[idx + 1] as u32 + add_g).min(255) as u8;
    buf[idx + 2] = (buf[idx + 2] as u32 + add_b).min(255) as u8;
    buf[idx + 3] = 255;
}

fn scope_draw_line(
    buf: &mut [u8],
    w: u32,
    h: u32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let steps = dx.max(dy).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let y = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        scope_blend_px(buf, w, h, x, y, rgb, alpha);
    }
}

fn scope_draw_rect_outline(
    buf: &mut [u8],
    w: u32,
    h: u32,
    cx: i32,
    cy: i32,
    half: i32,
    rgb: [u8; 3],
) {
    for d in -half..=half {
        scope_blend_px(buf, w, h, cx + d, cy - half, rgb, 0.9);
        scope_blend_px(buf, w, h, cx + d, cy + half, rgb, 0.9);
        scope_blend_px(buf, w, h, cx - half, cy + d, rgb, 0.9);
        scope_blend_px(buf, w, h, cx + half, cy + d, rgb, 0.9);
    }
}

/// Deterministically render a 2x2 broadcast/DI Video Scopes PNG (960x544):
/// - Top-Left: Luma Waveform (0-100 IRE)
/// - Top-Right: RGB Parade (R | G | B)
/// - Bottom-Left: Vectorscope (Rec.709 75% targets + Skin-Tone I-Line)
/// - Bottom-Right: RGB + Luma Histogram
pub fn render_color_scopes_sheet(
    src_w: u32,
    src_h: u32,
    final_rgba: &[u8],
    out_path: &Path,
) -> Result<(u32, u32, ColorScopesTelemetry), String> {
    let telemetry = compute_color_scopes_telemetry(src_w, src_h, final_rgba);

    let cell_w = 478u32;
    let cell_h = 270u32;
    let gap = 4u32;
    let sheet_w = cell_w * 2 + gap;
    let sheet_h = cell_h * 2 + gap;
    let mut sheet = vec![0u8; (sheet_w * sheet_h * 4) as usize];

    // Fill broadcast dark background (#0D1016)
    for px in sheet.chunks_exact_mut(4) {
        px[0] = 13;
        px[1] = 16;
        px[2] = 22;
        px[3] = 255;
    }

    // Panel divider bars
    for y in 0..sheet_h {
        for x in cell_w..cell_w + gap {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, x as i32, y as i32, [42, 48, 62], 1.0);
        }
    }
    for y in cell_h..cell_h + gap {
        for x in 0..sheet_w {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, x as i32, y as i32, [42, 48, 62], 1.0);
        }
    }

    let pad_top = 24u32;
    let pad_bot = 10u32;
    let pad_lr = 10u32;
    let plot_w = cell_w - pad_lr * 2;
    let plot_h = cell_h - pad_top - pad_bot;

    let draw_ire_graticules = |buf: &mut [u8], ox: u32, oy: u32| {
        for &(ire, col, dashed) in &[
            (0.0f32, [65, 72, 90], false),
            (0.18f32, [75, 95, 115], true),
            (0.50f32, [65, 76, 95], false),
            (0.70f32, [70, 82, 100], true),
            (1.00f32, [95, 85, 85], false),
        ] {
            let gy = oy + pad_top + ((1.0 - ire) * (plot_h - 1) as f32).round() as u32;
            for x in ox + pad_lr..ox + pad_lr + plot_w {
                if !dashed || (x / 4) % 2 == 0 {
                    scope_blend_px(buf, sheet_w, sheet_h, x as i32, gy as i32, col, 0.75);
                }
            }
        }
    };

    // ── 1. Top-Left: Luma Waveform (0-100 IRE) ──
    draw_ire_graticules(&mut sheet, 0, 0);
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    let wf_gain = (280.0 / (sh as f32).max(32.0)).clamp(1.0, 12.0);
    let step_x = (sw / plot_w).max(1);
    let step_y = (sh / 240).max(1);

    let mut luma_acc = vec![0u32; (plot_w * plot_h) as usize];
    let parade_col_w = (plot_w - 8) / 3;
    let mut parade_r = vec![0u32; (parade_col_w * plot_h) as usize];
    let mut parade_g = vec![0u32; (parade_col_w * plot_h) as usize];
    let mut parade_b = vec![0u32; (parade_col_w * plot_h) as usize];
    let mut hist_r = [0u32; 256];
    let mut hist_g = [0u32; 256];
    let mut hist_b = [0u32; 256];
    let mut hist_y = [0u32; 256];

    // Vectorscope plot region (Bottom-Left)
    let vs_ox = 0u32;
    let vs_oy = cell_h + gap;
    let vs_cx = (vs_ox + cell_w / 2) as i32;
    let vs_cy = (vs_oy + pad_top + plot_h / 2) as i32;
    let vs_radius = ((plot_h.min(plot_w) as f32) * 0.45).max(40.0);

    for y in (0..sh).step_by(step_y as usize) {
        for x in (0..sw).step_by(step_x as usize) {
            let idx = ((y * sw + x) * 4) as usize;
            if idx + 3 >= final_rgba.len() {
                continue;
            }
            let r8 = final_rgba[idx];
            let g8 = final_rgba[idx + 1];
            let b8 = final_rgba[idx + 2];
            let r = r8 as f32 / 255.0;
            let g = g8 as f32 / 255.0;
            let b = b8 as f32 / 255.0;
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

            // Accumulate Luma Waveform
            let wx = ((x as f32 / sw as f32) * (plot_w - 1) as f32) as u32;
            let wy = ((1.0 - luma) * (plot_h - 1) as f32).round() as u32;
            luma_acc[(wy * plot_w + wx) as usize] += 1;

            // Accumulate RGB Parade
            let px_c = ((x as f32 / sw as f32) * (parade_col_w - 1) as f32) as u32;
            let ry = ((1.0 - r) * (plot_h - 1) as f32).round() as u32;
            let gy = ((1.0 - g) * (plot_h - 1) as f32).round() as u32;
            let by = ((1.0 - b) * (plot_h - 1) as f32).round() as u32;
            parade_r[(ry * parade_col_w + px_c) as usize] += 1;
            parade_g[(gy * parade_col_w + px_c) as usize] += 1;
            parade_b[(by * parade_col_w + px_c) as usize] += 1;

            // Accumulate Histogram
            hist_r[r8 as usize] += 1;
            hist_g[g8 as usize] += 1;
            hist_b[b8 as usize] += 1;
            hist_y[(luma * 255.0).round() as usize] += 1;

            // Plot Vectorscope dot (Rec.709 Cb -> +X, Cr -> -Y)
            let cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
            let cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
            let vx = vs_cx + (cb * 2.0 * vs_radius).round() as i32;
            let vy = vs_cy - (cr * 2.0 * vs_radius).round() as i32;
            if vx >= (vs_ox + 4) as i32
                && vx < (vs_ox + cell_w - 4) as i32
                && vy >= (vs_oy + pad_top) as i32
                && vy < (vs_oy + cell_h - 4) as i32
            {
                let add_r = (r8 as u32 / 8).max(4);
                let add_g = (g8 as u32 / 8).max(4);
                let add_b = (b8 as u32 / 8).max(4);
                scope_add_px(&mut sheet, sheet_w, sheet_h, vx as u32, vy as u32, add_r, add_g, add_b);
            }
        }
    }

    // Paint Luma Waveform phosphor buffer
    for py in 0..plot_h {
        for px in 0..plot_w {
            let cnt = luma_acc[(py * plot_w + px) as usize];
            if cnt > 0 {
                let v = ((cnt as f32 * wf_gain * 18.0).min(255.0)) as u32;
                scope_add_px(
                    &mut sheet,
                    sheet_w,
                    sheet_h,
                    pad_lr + px,
                    pad_top + py,
                    v / 3,
                    v,
                    (v * 2) / 3,
                );
            }
        }
    }

    // ── 2. Top-Right: RGB Parade ──
    let p_ox = cell_w + gap;
    draw_ire_graticules(&mut sheet, p_ox, 0);
    let col_offsets = [
        p_ox + pad_lr,
        p_ox + pad_lr + parade_col_w + 4,
        p_ox + pad_lr + (parade_col_w + 4) * 2,
    ];
    for &sep_x in &[col_offsets[1] - 2, col_offsets[2] - 2] {
        for y in pad_top..pad_top + plot_h {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, sep_x as i32, y as i32, [45, 52, 68], 0.8);
        }
    }
    for py in 0..plot_h {
        for px in 0..parade_col_w {
            let idx = (py * parade_col_w + px) as usize;
            let vr = ((parade_r[idx] as f32 * wf_gain * 24.0).min(255.0)) as u32;
            let vg = ((parade_g[idx] as f32 * wf_gain * 24.0).min(255.0)) as u32;
            let vb = ((parade_b[idx] as f32 * wf_gain * 24.0).min(255.0)) as u32;
            if vr > 0 {
                scope_add_px(&mut sheet, sheet_w, sheet_h, col_offsets[0] + px, pad_top + py, vr, vr / 6, vr / 6);
            }
            if vg > 0 {
                scope_add_px(&mut sheet, sheet_w, sheet_h, col_offsets[1] + px, pad_top + py, vg / 6, vg, vg / 6);
            }
            if vb > 0 {
                scope_add_px(&mut sheet, sheet_w, sheet_h, col_offsets[2] + px, pad_top + py, vb / 5, vb / 3, vb);
            }
        }
    }

    // ── 3. Bottom-Left: Vectorscope Graticule, Skin-Tone I-Line & Rec.709 75% Targets ──
    for deg in 0..360 {
        let rad = (deg as f32).to_radians();
        for &(scale, col) in &[(0.50f32, [48, 56, 72]), (0.75f32, [75, 86, 108]), (1.0f32, [58, 66, 84])] {
            let x = vs_cx + (rad.cos() * vs_radius * scale).round() as i32;
            let y = vs_cy + (rad.sin() * vs_radius * scale).round() as i32;
            scope_blend_px(&mut sheet, sheet_w, sheet_h, x, y, col, 0.7);
        }
    }
    // Crosshair
    scope_draw_line(&mut sheet, sheet_w, sheet_h, vs_cx - vs_radius as i32, vs_cy, vs_cx + vs_radius as i32, vs_cy, [55, 62, 78], 0.65);
    scope_draw_line(&mut sheet, sheet_w, sheet_h, vs_cx, vs_cy - vs_radius as i32, vs_cx, vs_cy + vs_radius as i32, [55, 62, 78], 0.65);
    // Skin-Tone I-Line (~123° in Cb/Cr space: Cb = -0.545, Cr = +0.838)
    let skin_x = vs_cx + (-0.545 * vs_radius).round() as i32;
    let skin_y = vs_cy - (0.838 * vs_radius).round() as i32;
    scope_draw_line(&mut sheet, sheet_w, sheet_h, vs_cx, vs_cy, skin_x, skin_y, [240, 175, 95], 0.85);
    // 6 Rec.709 75% color target boxes (R, Yl, G, Cy, B, Mg)
    let targets_75: [([f32; 3], [u8; 3]); 6] = [
        ([0.75, 0.0, 0.0], [240, 75, 75]),
        ([0.75, 0.75, 0.0], [235, 220, 70]),
        ([0.0, 0.75, 0.0], [75, 230, 95]),
        ([0.0, 0.75, 0.75], [70, 225, 235]),
        ([0.0, 0.0, 0.75], [85, 130, 245]),
        ([0.75, 0.0, 0.75], [235, 85, 230]),
    ];
    for ([tr, tg, tb], box_col) in targets_75 {
        let cb = -0.1146 * tr - 0.3854 * tg + 0.5 * tb;
        let cr = 0.5 * tr - 0.4542 * tg - 0.0458 * tb;
        let tx = vs_cx + (cb * 2.0 * vs_radius).round() as i32;
        let ty = vs_cy - (cr * 2.0 * vs_radius).round() as i32;
        scope_draw_rect_outline(&mut sheet, sheet_w, sheet_h, tx, ty, 5, box_col);
    }

    // ── 4. Bottom-Right: RGB + Luma Histogram ──
    let h_ox = cell_w + gap;
    let h_oy = cell_h + gap;
    draw_ire_graticules(&mut sheet, h_ox, h_oy);
    let max_bin = hist_r
        .iter()
        .chain(hist_g.iter())
        .chain(hist_b.iter())
        .chain(hist_y.iter())
        .skip(2)
        .take(252)
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    for px in 0..plot_w {
        let bin = ((px as f32 / (plot_w - 1).max(1) as f32) * 255.0).round() as usize;
        let hr = ((hist_r[bin] as f32 / max_bin).sqrt().min(1.0) * (plot_h - 2) as f32) as u32;
        let hg = ((hist_g[bin] as f32 / max_bin).sqrt().min(1.0) * (plot_h - 2) as f32) as u32;
        let hb = ((hist_b[bin] as f32 / max_bin).sqrt().min(1.0) * (plot_h - 2) as f32) as u32;
        let hy = ((hist_y[bin] as f32 / max_bin).sqrt().min(1.0) * (plot_h - 2) as f32) as u32;
        let sx = h_ox + pad_lr + px;
        let base_y = h_oy + pad_top + plot_h - 1;
        for d in 0..hr {
            scope_add_px(&mut sheet, sheet_w, sheet_h, sx, base_y - d, 130, 20, 20);
        }
        for d in 0..hg {
            scope_add_px(&mut sheet, sheet_w, sheet_h, sx, base_y - d, 20, 130, 20);
        }
        for d in 0..hb {
            scope_add_px(&mut sheet, sheet_w, sheet_h, sx, base_y - d, 25, 55, 150);
        }
        if hy > 0 {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, sx as i32, (base_y - hy) as i32, [235, 240, 250], 0.9);
        }
    }
    // Highlight clipping warning bars on bins 0 & 255
    if telemetry.crushed_black_pct > 2.0 {
        for y in h_oy + pad_top..h_oy + pad_top + 14 {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, (h_ox + pad_lr) as i32, y as i32, [250, 90, 90], 0.95);
        }
    }
    if telemetry.max_channel_clip_pct > 2.0 {
        for y in h_oy + pad_top..h_oy + pad_top + 14 {
            scope_blend_px(&mut sheet, sheet_w, sheet_h, (h_ox + pad_lr + plot_w - 1) as i32, y as i32, [250, 90, 90], 0.95);
        }
    }

    // Stamp crisp uppercase panel headers
    let wf_lbl = format!(
        "LUMA WAVEFORM  P02:{:.0} P50:{:.0} P98:{:.0} IRE",
        telemetry.luma_p02 * 100.0,
        telemetry.luma_p50 * 100.0,
        telemetry.luma_p98 * 100.0
    );
    let pr_lbl = format!(
        "RGB PARADE  CLIP R:{:.1}% G:{:.1}% B:{:.1}%",
        telemetry.red_clip_pct, telemetry.green_clip_pct, telemetry.blue_clip_pct
    );
    let vs_lbl = format!(
        "VECTORSCOPE + SKIN I-LINE  HISAT:{:.1}%",
        telemetry.high_sat_pct
    );
    let hi_lbl = format!(
        "RGB HISTOGRAM  SPAN:{:.2} CRUSH:{:.1}%",
        telemetry.dynamic_range_span, telemetry.crushed_black_pct
    );
    stamp_tile_label(&mut sheet, sheet_w, sheet_h, 0, 0, cell_w, &wf_lbl);
    stamp_tile_label(&mut sheet, sheet_w, sheet_h, p_ox, 0, cell_w, &pr_lbl);
    stamp_tile_label(&mut sheet, sheet_w, sheet_h, vs_ox, vs_oy, cell_w, &vs_lbl);
    stamp_tile_label(&mut sheet, sheet_w, sheet_h, h_ox, h_oy, cell_w, &hi_lbl);

    save_rgba8_png(out_path, sheet_w, sheet_h, &sheet)?;
    Ok((sheet_w, sheet_h, telemetry))
}

/// Evaluate style-agnostic Film DI Color Grading QC (zero hardcoded Mood Presets).
pub fn evaluate_color_grading_qc(
    width: u32,
    height: u32,
    final_rgba: &[u8],
    nan_rgba: Option<&[u8]>,
    settings: &RenderSettings,
    cfg: &ColorGradingQcConfig,
) -> ColorGradingQcReport {
    let render_health = analyze_rgba_render_health(width, height, final_rgba, nan_rgba);
    let scopes = compute_color_scopes_telemetry(width, height, final_rgba);
    let ref_still_drift = cfg
        .ref_still_path
        .as_deref()
        .map(Path::new)
        .filter(|p| p.exists())
        .and_then(|p| analyze_color_script_drift(p, final_rgba).ok());

    let mut hard_errors = Vec::new();
    let mut warnings = Vec::new();
    let mut advisories = Vec::new();

    // ── Tier 1: Hard Style-Agnostic Technical Invariants ──
    if render_health.nan_alert_pixels > 0 {
        hard_errors.push(format!(
            "NaN/Inf corruption: {} invalid pixel(s) detected — inspect grading contrast/gamma/bloom parameters",
            render_health.nan_alert_pixels
        ));
    }
    let c = &settings.color;
    if !c.white_temp_k.is_finite() || !(1000.0..=15000.0).contains(&c.white_temp_k) {
        hard_errors.push(format!(
            "Invalid color.white_temp_k ({}) — must be finite within 1000..=15000 K",
            c.white_temp_k
        ));
    }
    if !c.custom_lut_intensity.is_finite() || !(0.0..=1.0).contains(&c.custom_lut_intensity) {
        hard_errors.push(format!(
            "Invalid color.custom_lut_intensity ({}) — must be finite within 0.0..=1.0",
            c.custom_lut_intensity
        ));
    }
    for (band_name, band) in [
        ("global", &c.global),
        ("shadows", &c.shadows),
        ("midtones", &c.midtones),
        ("highlights", &c.highlights),
    ] {
        let bad = band
            .saturation
            .iter()
            .chain(band.contrast.iter())
            .chain(band.gamma.iter())
            .chain(band.gain.iter())
            .chain(band.offset.iter())
            .any(|v| !v.is_finite());
        if bad {
            hard_errors.push(format!("Non-finite color wheel value in color.{band_name}"));
        }
    }
    if scopes.max_channel_clip_pct > cfg.max_channel_clip_pct {
        hard_errors.push(format!(
            "Single-channel gamut clipping explosion: max channel clipped {:.1}% > {:.1}% (R={:.1}%, G={:.1}%, B={:.1}%) — pull back gain/saturation or highlights",
            scopes.max_channel_clip_pct,
            cfg.max_channel_clip_pct,
            scopes.red_clip_pct,
            scopes.green_clip_pct,
            scopes.blue_clip_pct
        ));
    }
    if scopes.dynamic_range_span < cfg.min_dynamic_range_span {
        hard_errors.push(format!(
            "Dynamic range collapsed (p98 - p02 = {:.3} < {:.3}, mean_luma={:.3}) — check EV100, contrast, or black/white clip",
            scopes.dynamic_range_span, cfg.min_dynamic_range_span, scopes.mean_luma
        ));
    }

    // ── Tier 2: Objective Non-Blocking Broadcast/DI Warnings & Advisories ──
    if scopes.high_sat_pct > cfg.warn_high_sat_pct {
        warnings.push(format!(
            "Vectorscope high-saturation warning: {:.1}% of pixels exceed 75% Rec.709 chroma (>{:.1}%)",
            scopes.high_sat_pct, cfg.warn_high_sat_pct
        ));
    }
    if scopes.crushed_black_pct > 25.0 {
        warnings.push(format!(
            "Heavy shadow crush: {:.1}% pixels at pure black (<=2/255) — verify shadow lift / black_clip intentionally matches look",
            scopes.crushed_black_pct
        ));
    }
    advisories.push(format!(
        "RGB Parade band cast deltas: shadows={:.3}, midtones={:.3}, highlights={:.3}",
        scopes.shadow_cast_delta, scopes.midtone_cast_delta, scopes.highlight_cast_delta
    ));
    if !c.custom_lut_uri.trim().is_empty() {
        advisories.push(format!(
            "Active .cube LUT: '{}' (domain={:?}, intensity={:.2})",
            c.custom_lut_uri, c.custom_lut_domain, c.custom_lut_intensity
        ));
    }
    if let Some(ref drift) = ref_still_drift {
        for note in &drift.advisory_notes {
            advisories.push(format!("[Ref Still] {note}"));
        }
    }

    let mut score = 100.0f32;
    score -= (hard_errors.len() as f32) * 32.0;
    score -= (warnings.len() as f32) * 8.0;
    score = score.clamp(0.0, 100.0);
    let passed = hard_errors.is_empty();
    let summary = if passed {
        format!(
            "PASS ({score:.0}/100): span={:.2}, max_clip={:.1}%, hi_sat={:.1}%, {} warning(s)",
            scopes.dynamic_range_span,
            scopes.max_channel_clip_pct,
            scopes.high_sat_pct,
            warnings.len()
        )
    } else {
        format!(
            "FAIL ({score:.0}/100): {} hard error(s) — {}",
            hard_errors.len(),
            hard_errors[0]
        )
    };

    ColorGradingQcReport {
        passed,
        score,
        hard_errors,
        warnings,
        advisories,
        render_health,
        scopes,
        ref_still_drift,
        summary,
    }
}

#[cfg(test)]
mod color_grading_qc_tests {
    use super::*;

    #[test]
    fn renders_2x2_video_scopes_and_detects_channel_clipping_and_collapsed_range() {
        let (w, h) = (64u32, 64u32);
        // 1. Balanced gradient image -> passes QC & renders valid 960x544 PNG
        let mut good = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                good[idx] = ((x * 220 / w) + 20) as u8;
                good[idx + 1] = ((y * 200 / h) + 25) as u8;
                good[idx + 2] = (((x + y) * 180 / (w + h)) + 30) as u8;
                good[idx + 3] = 255;
            }
        }
        let tmp_dir = std::env::temp_dir().join("splax_scopes_unit_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let out_png = tmp_dir.join("scopes_2x2.png");
        let (sw, sh, tel) = render_color_scopes_sheet(w, h, &good, &out_png).expect("render scopes");
        assert_eq!((sw, sh), (960, 544));
        assert!(out_png.exists());
        assert!(tel.dynamic_range_span > 0.35);

        let settings = RenderSettings::default();
        let rep_ok = evaluate_color_grading_qc(w, h, &good, None, &settings, &ColorGradingQcConfig::default());
        assert!(rep_ok.passed, "Balanced gradient must pass DI QC: {}", rep_ok.summary);

        // 2. Red-channel gamut clipping explosion -> MUST fail hard error!
        let mut clipped = vec![0u8; (w * h * 4) as usize];
        for px in clipped.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 80;
            px[2] = 40;
            px[3] = 255;
        }
        let rep_clip = evaluate_color_grading_qc(w, h, &clipped, None, &settings, &ColorGradingQcConfig::default());
        assert!(!rep_clip.passed, "Clipped single-channel + flat range must fail hard QC");
        assert!(rep_clip.hard_errors.iter().any(|e| e.contains("clipping")));
        assert!(rep_clip.hard_errors.iter().any(|e| e.contains("Dynamic range collapsed")));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
