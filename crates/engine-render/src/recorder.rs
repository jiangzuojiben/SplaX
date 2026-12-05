//! Screen & sequence frame recording encoders:
//! - Pure-Rust **GIF89a** (lossless exact palette when <=256 colors, fast adaptive quantization otherwise, standard LZW)
//! - Pure-Rust **APNG** (lossless 32-bit RGBA animated PNG via PNG chunk assembly)
//! - **PNG frame sequence** (`frame_000001.png` + `recording_manifest.json` + optional Contact Sheet PNG)
//! - Optional **FFmpeg** video muxing (`.mp4`, `.webm`, `.mov`, `.mkv`) with optional synchronized WAV audio

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Supported output container / encoding formats for `splax render record`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingFormat {
    /// Directory of `frame_000001.png` files + `recording_manifest.json`.
    Frames,
    /// Pure-Rust animated GIF89a (zero external dependencies).
    Gif,
    /// Pure-Rust lossless 32-bit RGBA Animated PNG (zero external dependencies).
    Apng,
    /// H.264 MP4 via external `ffmpeg` binary.
    Mp4,
    /// VP9 WebM via external `ffmpeg` binary.
    Webm,
    /// QuickTime MOV (H.264) via external `ffmpeg` binary.
    Mov,
    /// Matroska MKV (H.264) via external `ffmpeg` binary.
    Mkv,
}

impl RecordingFormat {
    /// Parse an explicit format string (e.g. `"gif"`, `"apng"`, `"frames"`, `"mp4"`, `"webm"`, `"mov"`, `"mkv"`).
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "frames" | "png" | "pngs" | "dir" | "sequence" => Some(Self::Frames),
            "gif" => Some(Self::Gif),
            "apng" => Some(Self::Apng),
            "mp4" | "h264" => Some(Self::Mp4),
            "webm" | "vp9" => Some(Self::Webm),
            "mov" => Some(Self::Mov),
            "mkv" => Some(Self::Mkv),
            _ => None,
        }
    }

    /// Infer output format from destination path extension.
    /// Paths without a recognized animation/video extension default to `Frames` (directory).
    pub fn infer_from_path(path: &Path) -> Self {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("gif") => Self::Gif,
            Some("apng") => Self::Apng,
            Some("mp4") | Some("m4v") => Self::Mp4,
            Some("webm") => Self::Webm,
            Some("mov") => Self::Mov,
            Some("mkv") => Self::Mkv,
            _ => Self::Frames,
        }
    }

    /// Returns `true` if encoding this format requires an external `ffmpeg` binary.
    pub fn requires_ffmpeg(self) -> bool {
        matches!(self, Self::Mp4 | Self::Webm | Self::Mov | Self::Mkv)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::Gif => "gif",
            Self::Apng => "apng",
            Self::Mp4 => "mp4",
            Self::Webm => "webm",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
        }
    }
}

/// Per-frame metadata written into `recording_manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingFrameMeta {
    pub frame: u32,
    pub time: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    pub width: u32,
    pub height: u32,
}

/// Summary & manifest returned by `splax render record` and optionally persisted to `recording_manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingManifest {
    pub output: String,
    pub format: RecordingFormat,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub duration_sec: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact_sheet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_wav: Option<String>,
    pub frames: Vec<RecordingFrameMeta>,
}

/// Captured raw RGBA8 frame buffer ready for encoding.
#[derive(Clone, Debug)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub time: f32,
    pub rgba: Vec<u8>,
}

/// Finalization options for encoding captured RGBA8 frames to disk.
#[derive(Clone, Debug)]
pub struct RecordingEncodeOptions {
    pub out: PathBuf,
    pub format: RecordingFormat,
    pub fps: f32,
    pub keep_frames: bool,
    pub sheet_cols: Option<u32>,
    pub audio_wav: Option<PathBuf>,
    pub ffmpeg_bin: Option<PathBuf>,
}

/// Resolve the `ffmpeg` executable path from explicit override, `SPLAX_FFMPEG`, or `PATH`.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_ffmpeg_bin(explicit: Option<&Path>) -> Result<PathBuf, String> {
    let candidate = explicit
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("SPLAX_FFMPEG").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let status = std::process::Command::new(&candidate)
        .arg("-version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    match status {
        Ok(s) if s.success() => Ok(candidate),
        _ => Err(format!(
            "ffmpeg executable '{}' not found or failed to run. Install ffmpeg (or set SPLAX_FFMPEG / --ffmpeg), or use a built-in zero-dependency output format: `.gif`, `.apng`, or a frames directory (`--format frames`).",
            candidate.display()
        )),
    }
}

#[cfg(target_arch = "wasm32")]
pub fn resolve_ffmpeg_bin(_explicit: Option<&Path>) -> Result<PathBuf, String> {
    Err("ffmpeg video encoding is unavailable on wasm32 targets; use `.gif`, `.apng`, or `frames`".into())
}

/// Validate that the requested format can be encoded on this host before capturing frames.
pub fn preflight_format(format: RecordingFormat, ffmpeg_bin: Option<&Path>) -> Result<(), String> {
    if format.requires_ffmpeg() {
        resolve_ffmpeg_bin(ffmpeg_bin)?;
    }
    Ok(())
}

/// Normalize all frames to the first frame's dimensions (resizing with nearest-neighbor if a live viewport resized mid-recording).
fn normalize_frame_dimensions(frames: &[CapturedFrame]) -> Result<(u32, u32, Vec<Vec<u8>>), String> {
    let first = frames
        .first()
        .ok_or_else(|| "Cannot encode recording with 0 captured frames".to_string())?;
    let w = first.width.max(1);
    let h = first.height.max(1);
    let expected = (w as usize) * (h as usize) * 4;

    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        if f.width == w && f.height == h && f.rgba.len() == expected {
            out.push(f.rgba.clone());
        } else {
            let src = image::RgbaImage::from_raw(f.width, f.height, f.rgba.clone())
                .ok_or_else(|| {
                    format!(
                        "Invalid RGBA frame buffer ({}x{}, {} bytes)",
                        f.width,
                        f.height,
                        f.rgba.len()
                    )
                })?;
            let resized =
                image::imageops::resize(&src, w, h, image::imageops::FilterType::Nearest);
            out.push(resized.into_raw());
        }
    }
    Ok((w, h, out))
}

/// Encode captured RGBA8 frames into the requested target format (`Frames`, `Gif`, `Apng`, `Mp4`, `Webm`, `Mov`, `Mkv`)
/// along with optional PNG frame retention, Contact Sheet PNG, and `recording_manifest.json`.
pub fn finalize_recording(
    frames: &[CapturedFrame],
    opts: &RecordingEncodeOptions,
) -> Result<RecordingManifest, String> {
    if frames.is_empty() {
        return Err("No frames were captured for recording".to_string());
    }

    let fps = opts.fps.clamp(1.0, 120.0);
    let (width, height, norm_rgba) = normalize_frame_dimensions(frames)?;

    // Determine directories for frames / contact sheet / manifest
    let write_frames = opts.format == RecordingFormat::Frames || opts.keep_frames;
    let frames_dir: Option<PathBuf> = if opts.format == RecordingFormat::Frames {
        Some(opts.out.clone())
    } else if opts.keep_frames {
        let stem = opts
            .out
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("recording");
        let parent = opts
            .out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Some(parent.join(format!("{stem}_frames")))
    } else {
        None
    };

    if let Some(ref fdir) = frames_dir {
        std::fs::create_dir_all(fdir)
            .map_err(|e| format!("Failed creating frames dir '{}': {e}", fdir.display()))?;
    }
    if opts.format != RecordingFormat::Frames {
        if let Some(parent) = opts.out.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!("Failed creating output dir '{}': {e}", parent.display())
                })?;
            }
        }
    }

    // 1. Write individual PNG frames if requested (or when format == Frames)
    let mut frame_metas = Vec::with_capacity(frames.len());
    for (idx, (meta_src, rgba)) in frames.iter().zip(norm_rgba.iter()).enumerate() {
        let frame_no = (idx as u32) + 1;
        let file_rel = if write_frames {
            let fname = format!("frame_{frame_no:06}.png");
            let fpath = frames_dir.as_ref().unwrap().join(&fname);
            crate::pipeline::save_rgba8_png(&fpath, rgba, width, height)?;
            Some(fname)
        } else {
            None
        };
        frame_metas.push(RecordingFrameMeta {
            frame: frame_no,
            time: meta_src.time,
            file: file_rel,
            width,
            height,
        });
    }

    // 2. Encode animation / video container if not purely Frames
    match opts.format {
        RecordingFormat::Frames => {}
        RecordingFormat::Gif => {
            encode_gif89a(&opts.out, width, height, fps, &norm_rgba)?;
        }
        RecordingFormat::Apng => {
            encode_apng(&opts.out, width, height, fps, &norm_rgba)?;
        }
        RecordingFormat::Mp4
        | RecordingFormat::Webm
        | RecordingFormat::Mov
        | RecordingFormat::Mkv => {
            encode_ffmpeg(
                &opts.out,
                opts.format,
                width,
                height,
                fps,
                &norm_rgba,
                opts.audio_wav.as_deref(),
                opts.ffmpeg_bin.as_deref(),
            )?;
        }
    }

    // 3. Optional Contact Sheet PNG
    let contact_sheet_path = if let Some(cols) = opts.sheet_cols {
        let cols = cols.clamp(1, 16);
        let rows = (norm_rgba.len() as u32).div_ceil(cols);
        let mut sheet = image::RgbaImage::from_pixel(
            width * cols,
            height * rows,
            image::Rgba([14, 16, 22, 255]),
        );
        for (idx, rgba) in norm_rgba.iter().enumerate() {
            let cx = (idx as u32 % cols) * width;
            let cy = (idx as u32 / cols) * height;
            if let Some(tile) = image::RgbaImage::from_raw(width, height, rgba.clone()) {
                image::imageops::overlay(&mut sheet, &tile, cx as i64, cy as i64);
            }
        }
        let spath = if let Some(ref fdir) = frames_dir {
            fdir.join("contact_sheet.png")
        } else {
            let stem = opts
                .out
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("recording");
            let parent = opts
                .out
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            parent.join(format!("{stem}_contact_sheet.png"))
        };
        sheet
            .save(&spath)
            .map_err(|e| format!("Failed saving contact sheet '{}': {e}", spath.display()))?;
        Some(spath.display().to_string())
    } else {
        None
    };

    // 4. Write `recording_manifest.json` when outputting a frames directory
    let duration_sec = (frames.len() as f32) / fps;
    let manifest_path = if let Some(ref fdir) = frames_dir {
        Some(fdir.join("recording_manifest.json"))
    } else {
        None
    };

    let manifest = RecordingManifest {
        output: opts.out.display().to_string(),
        format: opts.format,
        fps,
        width,
        height,
        frame_count: frames.len() as u32,
        duration_sec,
        frames_dir: frames_dir.as_ref().map(|p| p.display().to_string()),
        manifest_path: manifest_path.as_ref().map(|p| p.display().to_string()),
        contact_sheet: contact_sheet_path,
        audio_wav: opts.audio_wav.as_ref().map(|p| p.display().to_string()),
        frames: frame_metas,
    };

    if let Some(ref mpath) = manifest_path {
        let json_str = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Failed to serialize recording_manifest.json: {e}"))?;
        std::fs::write(mpath, json_str)
            .map_err(|e| format!("Failed to write '{}': {e}", mpath.display()))?;
    }

    Ok(manifest)
}

// ============================================================================
// Pure-Rust GIF89a Animated Encoder (Zero External Dependencies)
// ============================================================================

/// Encode RGBA8 frames to an animated GIF89a file.
/// Uses an exact lossless local color table whenever a frame has <= 256 unique RGB colors
/// (ideal for pixel-art scenes!), and falls back to an adaptive 256-color popularity+3-3-2 palette otherwise.
pub fn encode_gif89a(
    path: &Path,
    width: u32,
    height: u32,
    fps: f32,
    frames: &[Vec<u8>],
) -> Result<(), String> {
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err(format!(
            "GIF89a dimensions {width}x{height} out of valid 1..65535 range"
        ));
    }
    let w16 = width as u16;
    let h16 = height as u16;
    let delay_cs = ((100.0 / fps.clamp(1.0, 100.0)).round() as u16).max(2);

    let mut out: Vec<u8> = Vec::with_capacity(frames.len() * (width as usize * height as usize / 2 + 1024));

    // Header: GIF89a
    out.extend_from_slice(b"GIF89a");

    // Logical Screen Descriptor (no global color table; each frame carries an optimal local 256-color table)
    out.extend_from_slice(&w16.to_le_bytes());
    out.extend_from_slice(&h16.to_le_bytes());
    out.push(0x70); // GCT=0, ColorRes=7 (8-bit), Sort=0, GCTSize=0
    out.push(0x00); // Background color index
    out.push(0x00); // Pixel aspect ratio

    // NETSCAPE2.0 Application Extension for infinite looping
    out.extend_from_slice(&[
        0x21, 0xFF, 0x0B, b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0', 0x03,
        0x01, 0x00, 0x00, 0x00,
    ]);

    for rgba in frames {
        let (palette, indices) = quantize_frame_to_256(rgba);

        // Graphic Control Extension
        out.push(0x21); // Extension introducer
        out.push(0xF9); // Graphic Control Label
        out.push(0x04); // Block size
        out.push(0x04); // Disposal method = 1 (do not dispose), no transparency
        out.extend_from_slice(&delay_cs.to_le_bytes());
        out.push(0x00); // Transparent color index (unused)
        out.push(0x00); // Block terminator

        // Image Descriptor (with Local Color Table of 256 entries -> packed 0x87)
        out.push(0x2C);
        out.extend_from_slice(&0u16.to_le_bytes()); // left
        out.extend_from_slice(&0u16.to_le_bytes()); // top
        out.extend_from_slice(&w16.to_le_bytes());
        out.extend_from_slice(&h16.to_le_bytes());
        out.push(0x87); // LCT=1, Interlace=0, Sort=0, Size=7 (2^(7+1)=256)

        // Local Color Table (256 * 3 bytes)
        out.extend_from_slice(&palette);

        // Image Data (LZW min code size = 8)
        let min_code_size = 8u8;
        out.push(min_code_size);
        let lzw_bytes = gif_lzw_encode(&indices, min_code_size);
        for chunk in lzw_bytes.chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0x00); // Sub-block terminator
    }

    // Trailer
    out.push(0x3B);

    std::fs::write(path, out).map_err(|e| format!("Failed writing GIF '{}': {e}", path.display()))
}

/// Quantize an RGBA8 buffer to a 256-entry RGB palette (768 bytes) + 8-bit palette indices.
/// If the frame has <= 256 distinct RGB colors (common in pixel-art), uses an exact lossless palette.
/// Otherwise builds an adaptive 256-color palette (top frequent 5-bit buckets + 3-3-2 fallback) and maps each pixel.
fn quantize_frame_to_256(rgba: &[u8]) -> ([u8; 768], Vec<u8>) {
    let pixel_count = rgba.len() / 4;
    let mut exact_map: HashMap<u32, u8> = HashMap::with_capacity(256);
    let mut exact_pal = [0u8; 768];
    let mut exact_ok = true;

    for px in rgba.chunks_exact(4) {
        let key = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
        if !exact_map.contains_key(&key) {
            let next = exact_map.len();
            if next >= 256 {
                exact_ok = false;
                break;
            }
            exact_map.insert(key, next as u8);
            exact_pal[next * 3] = px[0];
            exact_pal[next * 3 + 1] = px[1];
            exact_pal[next * 3 + 2] = px[2];
        }
    }

    if exact_ok {
        let mut indices = Vec::with_capacity(pixel_count);
        for px in rgba.chunks_exact(4) {
            let key = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
            indices.push(exact_map[&key]);
        }
        return (exact_pal, indices);
    }

    // Adaptive 5-5-5 histogram quantization -> top 256 populated buckets (averaged RGB)
    let mut hist: HashMap<u16, (u64, u64, u64, u64)> = HashMap::with_capacity(2048);
    for px in rgba.chunks_exact(4) {
        let k = (((px[0] as u16) >> 3) << 10) | (((px[1] as u16) >> 3) << 5) | ((px[2] as u16) >> 3);
        let entry = hist.entry(k).or_insert((0, 0, 0, 0));
        entry.0 += 1;
        entry.1 += px[0] as u64;
        entry.2 += px[1] as u64;
        entry.3 += px[2] as u64;
    }

    let mut buckets: Vec<(u16, u64, u8, u8, u8)> = hist
        .iter()
        .map(|(&k, &(cnt, sr, sg, sb))| {
            (
                k,
                cnt,
                (sr / cnt).min(255) as u8,
                (sg / cnt).min(255) as u8,
                (sb / cnt).min(255) as u8,
            )
        })
        .collect();
    buckets.sort_unstable_by(|a, b| b.1.cmp(&a.1));

    let mut palette = [0u8; 768];
    let pal_len = buckets.len().min(256);
    for (i, &(_, _, r, g, b)) in buckets.iter().take(pal_len).enumerate() {
        palette[i * 3] = r;
        palette[i * 3 + 1] = g;
        palette[i * 3 + 2] = b;
    }

    // Map each unique 5-5-5 bucket to its nearest chosen palette entry (fast O(unique_buckets * 256))
    let mut lut: HashMap<u16, u8> = HashMap::with_capacity(buckets.len());
    for (rank, &(k, _, r, g, b)) in buckets.iter().enumerate() {
        if rank < pal_len {
            lut.insert(k, rank as u8);
        } else {
            let mut best_idx = 0u8;
            let mut best_dist = i32::MAX;
            for pi in 0..pal_len {
                let dr = r as i32 - palette[pi * 3] as i32;
                let dg = g as i32 - palette[pi * 3 + 1] as i32;
                let db = b as i32 - palette[pi * 3 + 2] as i32;
                // Perceptually weighted squared RGB distance
                let dist = dr * dr * 2 + dg * dg * 4 + db * db;
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = pi as u8;
                }
            }
            lut.insert(k, best_idx);
        }
    }

    let mut indices = Vec::with_capacity(pixel_count);
    for px in rgba.chunks_exact(4) {
        let k = (((px[0] as u16) >> 3) << 10) | (((px[1] as u16) >> 3) << 5) | ((px[2] as u16) >> 3);
        indices.push(*lut.get(&k).unwrap_or(&0));
    }
    (palette, indices)
}

/// Spec-compliant GIF LZW encoder (LSB-first bit packing, clear code resets at 4096).
fn gif_lzw_encode(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let clear_code: u16 = 1 << min_code_size;
    let eoi_code: u16 = clear_code + 1;
    let mut next_code: u16 = clear_code + 2;
    let mut code_size: u8 = min_code_size + 1;

    let mut out = Vec::with_capacity(indices.len() / 2 + 16);
    let mut bit_buf: u32 = 0;
    let mut bit_cnt: u8 = 0;

    let mut emit = |code: u16, width: u8| {
        bit_buf |= (code as u32) << bit_cnt;
        bit_cnt += width;
        while bit_cnt >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    };

    emit(clear_code, code_size);
    if indices.is_empty() {
        emit(eoi_code, code_size);
        if bit_cnt > 0 {
            out.push((bit_buf & 0xFF) as u8);
        }
        return out;
    }

    // Flat hash table mapping ((prefix << 8) | suffix) -> code
    let mut table: HashMap<u32, u16> = HashMap::with_capacity(4096);
    let mut prefix: u16 = indices[0] as u16;

    for &byte in &indices[1..] {
        let key = ((prefix as u32) << 8) | (byte as u32);
        if let Some(&existing) = table.get(&key) {
            prefix = existing;
        } else {
            emit(prefix, code_size);
            if next_code < 4096 {
                table.insert(key, next_code);
                if next_code == (1u16 << code_size) && code_size < 12 {
                    code_size += 1;
                }
                next_code += 1;
            } else {
                emit(clear_code, code_size);
                table.clear();
                next_code = clear_code + 2;
                code_size = min_code_size + 1;
            }
            prefix = byte as u16;
        }
    }

    emit(prefix, code_size);
    emit(eoi_code, code_size);
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
    out
}

// ============================================================================
// Pure-Rust APNG Lossless 32-bit Animated PNG Encoder
// ============================================================================

/// Encode RGBA8 frames into a lossless Animated PNG (`.apng`) using standard PNG encoding
/// for each frame and assembling valid `acTL` / `fcTL` / `fdAT` chunks with IEEE CRC-32.
pub fn encode_apng(
    path: &Path,
    width: u32,
    height: u32,
    fps: f32,
    frames: &[Vec<u8>],
) -> Result<(), String> {
    if frames.is_empty() {
        return Err("Cannot encode APNG with 0 frames".into());
    }
    let num_frames = frames.len() as u32;
    let delay_den: u16 = 1000;
    let delay_num: u16 = ((1000.0 / fps.clamp(1.0, 120.0)).round() as u32)
        .clamp(1, u16::MAX as u32) as u16;

    let mut encoded_pngs: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
    for rgba in frames {
        let mut buf = Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut buf,
            rgba,
            width,
            height,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .map_err(|e| format!("Failed encoding APNG frame PNG: {e}"))?;
        encoded_pngs.push(buf.into_inner());
    }

    let (ihdr_data, first_idats) = parse_png_ihdr_and_idats(&encoded_pngs[0])?;

    let mut out = Vec::with_capacity(encoded_pngs.iter().map(|b| b.len()).sum::<usize>() + 1024);
    // PNG signature
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    // IHDR
    write_png_chunk(&mut out, *b"IHDR", &ihdr_data);
    // acTL (num_frames, num_plays=0 for infinite loop)
    let mut actl = [0u8; 8];
    actl[0..4].copy_from_slice(&num_frames.to_be_bytes());
    actl[4..8].copy_from_slice(&0u32.to_be_bytes());
    write_png_chunk(&mut out, *b"acTL", &actl);

    let mut seq_num: u32 = 0;

    // Frame 0 uses fcTL + IDAT
    let fctl0 = build_fctl_payload(seq_num, width, height, delay_num, delay_den);
    seq_num += 1;
    write_png_chunk(&mut out, *b"fcTL", &fctl0);
    for idat in &first_idats {
        write_png_chunk(&mut out, *b"IDAT", idat);
    }

    // Subsequent frames use fcTL + fdAT
    for png_bytes in &encoded_pngs[1..] {
        let (_, idats) = parse_png_ihdr_and_idats(png_bytes)?;
        let fctl = build_fctl_payload(seq_num, width, height, delay_num, delay_den);
        seq_num += 1;
        write_png_chunk(&mut out, *b"fcTL", &fctl);
        for idat in &idats {
            let mut fdat = Vec::with_capacity(4 + idat.len());
            fdat.extend_from_slice(&seq_num.to_be_bytes());
            seq_num += 1;
            fdat.extend_from_slice(idat);
            write_png_chunk(&mut out, *b"fdAT", &fdat);
        }
    }

    // IEND
    write_png_chunk(&mut out, *b"IEND", &[]);

    std::fs::write(path, out).map_err(|e| format!("Failed writing APNG '{}': {e}", path.display()))
}

fn build_fctl_payload(
    seq_num: u32,
    width: u32,
    height: u32,
    delay_num: u16,
    delay_den: u16,
) -> [u8; 26] {
    let mut b = [0u8; 26];
    b[0..4].copy_from_slice(&seq_num.to_be_bytes());
    b[4..8].copy_from_slice(&width.to_be_bytes());
    b[8..12].copy_from_slice(&height.to_be_bytes());
    b[12..16].copy_from_slice(&0u32.to_be_bytes()); // x_offset
    b[16..20].copy_from_slice(&0u32.to_be_bytes()); // y_offset
    b[20..22].copy_from_slice(&delay_num.to_be_bytes());
    b[22..24].copy_from_slice(&delay_den.to_be_bytes());
    b[24] = 0; // APNG_DISPOSE_OP_NONE
    b[25] = 0; // APNG_BLEND_OP_SOURCE
    b
}

fn parse_png_ihdr_and_idats(png: &[u8]) -> Result<(Vec<u8>, Vec<Vec<u8>>), String> {
    if png.len() < 8 || &png[0..8] != [137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("Invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut ihdr = None;
    let mut idats = Vec::new();
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        if data_end + 4 > png.len() {
            return Err("Truncated PNG chunk".into());
        }
        if ctype == b"IHDR" {
            ihdr = Some(png[data_start..data_end].to_vec());
        } else if ctype == b"IDAT" {
            idats.push(png[data_start..data_end].to_vec());
        }
        pos = data_end + 4;
    }
    let ihdr = ihdr.ok_or_else(|| "PNG missing IHDR chunk".to_string())?;
    if idats.is_empty() {
        return Err("PNG missing IDAT chunk".into());
    }
    Ok((ihdr, idats))
}

fn write_png_chunk(out: &mut Vec<u8>, ctype: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&ctype);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&ctype, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(ctype: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in ctype.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ============================================================================
// External FFmpeg Video Muxer (MP4 / WebM / MOV / MKV)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn encode_ffmpeg(
    path: &Path,
    format: RecordingFormat,
    width: u32,
    height: u32,
    fps: f32,
    frames: &[Vec<u8>],
    audio_wav: Option<&Path>,
    ffmpeg_bin: Option<&Path>,
) -> Result<(), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = resolve_ffmpeg_bin(ffmpeg_bin)?;
    let mut cmd = Command::new(&bin);
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgba")
        .arg("-s")
        .arg(format!("{width}x{height}"))
        .arg("-r")
        .arg(format!("{fps:.4}"))
        .arg("-i")
        .arg("-");

    let has_audio = audio_wav.is_some_and(|p| p.exists());
    if let Some(wav) = audio_wav {
        if has_audio {
            cmd.arg("-i").arg(wav);
        }
    }

    // Ensure even dimensions for yuv420p compatibility via pad filter when needed
    if width % 2 != 0 || height % 2 != 0 {
        cmd.arg("-vf").arg("pad=ceil(iw/2)*2:ceil(ih/2)*2");
    }

    match format {
        RecordingFormat::Mp4 | RecordingFormat::Mov => {
            cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]);
            if format == RecordingFormat::Mp4 {
                cmd.args(["-movflags", "+faststart"]);
            }
            if has_audio {
                cmd.args(["-c:a", "aac", "-shortest"]);
            }
        }
        RecordingFormat::Mkv => {
            cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]);
            if has_audio {
                cmd.args(["-c:a", "aac", "-shortest"]);
            }
        }
        RecordingFormat::Webm => {
            cmd.args(["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "28", "-b:v", "0"]);
            if has_audio {
                cmd.args(["-c:a", "libopus", "-shortest"]);
            }
        }
        _ => unreachable!(),
    }

    cmd.arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning ffmpeg '{}': {e}", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        for rgba in frames {
            stdin
                .write_all(rgba)
                .map_err(|e| format!("Failed piping raw RGBA frames to ffmpeg: {e}"))?;
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for ffmpeg: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffmpeg exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
fn encode_ffmpeg(
    _path: &Path,
    _format: RecordingFormat,
    _width: u32,
    _height: u32,
    _fps: f32,
    _frames: &[Vec<u8>],
    _audio_wav: Option<&Path>,
    _ffmpeg_bin: Option<&Path>,
) -> Result<(), String> {
    Err("ffmpeg encoding is not supported on wasm32".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_frames(w: u32, h: u32, count: usize, gradient: bool) -> Vec<CapturedFrame> {
        (0..count)
            .map(|fi| {
                let mut rgba = vec![0u8; (w * h * 4) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let i = ((y * w + x) * 4) as usize;
                        if gradient {
                            rgba[i] = ((x * 7 + fi as u32 * 23) % 256) as u8;
                            rgba[i + 1] = ((y * 11 + fi as u32 * 13) % 256) as u8;
                            rgba[i + 2] = (((x + y) * 5 + fi as u32 * 31) % 256) as u8;
                            rgba[i + 3] = 255;
                        } else {
                            // Crisp 4-color pixel-art pattern (tests exact palette path)
                            let band = ((x / 8) + (y / 8) + fi as u32) % 4;
                            let rgb = match band {
                                0 => [20, 24, 46],
                                1 => [210, 82, 66],
                                2 => [94, 198, 128],
                                _ => [244, 224, 120],
                            };
                            rgba[i] = rgb[0];
                            rgba[i + 1] = rgb[1];
                            rgba[i + 2] = rgb[2];
                            rgba[i + 3] = 255;
                        }
                    }
                }
                CapturedFrame {
                    width: w,
                    height: h,
                    time: fi as f32 / 15.0,
                    rgba,
                }
            })
            .collect()
    }

    #[test]
    fn gif89a_encodes_exact_and_quantized_frames() {
        let tmp = std::env::temp_dir().join("splax_recorder_test_gif");
        let _ = std::fs::create_dir_all(&tmp);

        for (name, grad) in [("pixel_exact.gif", false), ("truecolor_quant.gif", true)] {
            let out = tmp.join(name);
            let frames = make_test_frames(48, 32, 4, grad);
            let manifest = finalize_recording(
                &frames,
                &RecordingEncodeOptions {
                    out: out.clone(),
                    format: RecordingFormat::Gif,
                    fps: 15.0,
                    keep_frames: false,
                    sheet_cols: Some(2),
                    audio_wav: None,
                    ffmpeg_bin: None,
                },
            )
            .expect("GIF finalize should succeed");
            assert_eq!(manifest.frame_count, 4);
            assert_eq!(manifest.width, 48);
            assert_eq!(manifest.height, 32);
            assert!(manifest.contact_sheet.is_some());

            let bytes = std::fs::read(&out).expect("GIF file should exist");
            assert_eq!(&bytes[0..6], b"GIF89a");
            assert_eq!(bytes[bytes.len() - 1], 0x3B);
            assert!(bytes.len() > 256);
        }
    }

    #[test]
    fn apng_encodes_valid_lossless_chunks() {
        let tmp = std::env::temp_dir().join("splax_recorder_test_apng");
        let _ = std::fs::create_dir_all(&tmp);
        let out = tmp.join("clip.apng");
        let frames = make_test_frames(32, 24, 3, true);
        let manifest = finalize_recording(
            &frames,
            &RecordingEncodeOptions {
                out: out.clone(),
                format: RecordingFormat::Apng,
                fps: 12.0,
                keep_frames: false,
                sheet_cols: None,
                audio_wav: None,
                ffmpeg_bin: None,
            },
        )
        .expect("APNG finalize should succeed");
        assert_eq!(manifest.frame_count, 3);
        let bytes = std::fs::read(&out).expect("APNG file should exist");
        assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(bytes.windows(4).any(|w| w == b"acTL"));
        assert!(bytes.windows(4).filter(|w| *w == b"fcTL").count() == 3);
        assert!(bytes.windows(4).any(|w| w == b"fdAT"));
        assert!(bytes.windows(4).any(|w| w == b"IEND"));
        // First frame must be decodable as a valid PNG image
        let img = image::load_from_memory(&bytes).expect("APNG first frame should decode as PNG");
        assert_eq!(img.width(), 32);
        assert_eq!(img.height(), 24);
    }

    #[test]
    fn frames_directory_writes_pngs_and_manifest() {
        let tmp = std::env::temp_dir().join("splax_recorder_test_frames");
        let _ = std::fs::remove_dir_all(&tmp);
        let frames = make_test_frames(24, 16, 3, false);
        let manifest = finalize_recording(
            &frames,
            &RecordingEncodeOptions {
                out: tmp.clone(),
                format: RecordingFormat::Frames,
                fps: 10.0,
                keep_frames: false,
                sheet_cols: Some(3),
                audio_wav: None,
                ffmpeg_bin: None,
            },
        )
        .expect("Frames finalize should succeed");
        assert_eq!(manifest.frame_count, 3);
        assert!(tmp.join("frame_000001.png").exists());
        assert!(tmp.join("frame_000003.png").exists());
        assert!(tmp.join("contact_sheet.png").exists());
        assert!(tmp.join("recording_manifest.json").exists());
    }

    #[test]
    fn format_inference_and_missing_ffmpeg_error() {
        assert_eq!(RecordingFormat::infer_from_path(Path::new("a.gif")), RecordingFormat::Gif);
        assert_eq!(RecordingFormat::infer_from_path(Path::new("a.apng")), RecordingFormat::Apng);
        assert_eq!(RecordingFormat::infer_from_path(Path::new("a.mp4")), RecordingFormat::Mp4);
        assert_eq!(RecordingFormat::infer_from_path(Path::new("a.webm")), RecordingFormat::Webm);
        assert_eq!(RecordingFormat::infer_from_path(Path::new("out_dir")), RecordingFormat::Frames);

        let err = preflight_format(
            RecordingFormat::Mp4,
            Some(Path::new("__nonexistent_ffmpeg_binary__")),
        )
        .unwrap_err();
        assert!(err.contains("ffmpeg"));
    }
}
