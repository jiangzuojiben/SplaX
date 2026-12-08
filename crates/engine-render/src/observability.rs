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

/// Curated 3x3 diagnostic contact sheet presets for `claw render debug-sheet`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DebugSheetPreset {
    /// Final, Direct, Direct Diffuse, Direct Specular, Indirect, Shadows, Hybrid AO, False Color EV, Light Complexity
    Lighting,
    /// Final, Base Color, Normals, Roughness, Metallic, Material AO, Emissive, Shading Model, PBR Validator
    Material,
    /// Final, Direct, Indirect, Sky IBL, Surfel VCT, World 3D RC, SSR, Hybrid AO, Bent Normals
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
}
