use crate::types::{AudioBuffer, AudioFrame, DEFAULT_MIX_RATE, MAX_DECODED_FRAMES};
use std::io::Cursor;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decode any audio file supported by `symphonia` (`.wav`, `.ogg` Vorbis, `.mp3`, `.flac`, `.m4a`/AAC)
/// from disk and resample to `target_rate` (default 48 kHz) stereo `AudioBuffer`.
pub fn decode_audio_file(path: &Path, target_rate: u32) -> Result<AudioBuffer, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat audio file '{}': {e}", path.display()))?;
    if meta.len() > 128 * 1024 * 1024 {
        return Err(format!(
            "Audio file '{}' exceeds 128 MiB safety limit ({} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read audio file '{}': {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    decode_audio_bytes(&bytes, ext.as_deref(), target_rate)
}

/// Decode raw audio bytes via `symphonia` with strict OOM frame cap & Hermite resampling.
pub fn decode_audio_bytes(
    bytes: &[u8],
    extension_hint: Option<&str>,
    target_rate: u32,
) -> Result<AudioBuffer, String> {
    if bytes.is_empty() {
        return Err("Audio data is empty".to_string());
    }
    if bytes.len() > 128 * 1024 * 1024 {
        return Err("Audio asset exceeds 128 MiB safety limit".to_string());
    }
    let target_rate = if target_rate >= 8_000 {
        target_rate
    } else {
        DEFAULT_MIX_RATE
    };

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = extension_hint {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Failed to probe audio format: {e}"))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "No supported audio track found".to_string())?;
    let track_id = track.id;
    let src_rate = track.codec_params.sample_rate.unwrap_or(target_rate);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Failed to create audio decoder: {e}"))?;

    let mut frames: Vec<AudioFrame> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(ref ioe))
                if ioe.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                if !frames.is_empty() {
                    break;
                }
                return Err(format!("Audio packet read error: {e}"));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => {
                if !frames.is_empty() {
                    break;
                }
                return Err(format!("Audio decode error: {e}"));
            }
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let cap = decoded.capacity() as u64;
        let sb = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(cap, spec));
        if sb.capacity() < decoded.frames() * channels {
            *sb = SampleBuffer::<f32>::new(cap, spec);
        }
        sb.copy_interleaved_ref(decoded);
        let samples = sb.samples();
        let frame_count = samples.len() / channels;
        if frames.len().saturating_add(frame_count) > MAX_DECODED_FRAMES {
            return Err(format!(
                "Audio stream exceeds safety limit of {MAX_DECODED_FRAMES} frames"
            ));
        }

        for f in 0..frame_count {
            let base = f * channels;
            let (l, r) = if channels == 1 {
                let s = samples[base];
                (s, s)
            } else {
                (samples[base], samples[base + 1])
            };
            frames.push(AudioFrame::new(l, r).sanitize());
        }
    }

    if frames.is_empty() {
        return Err("Decoded audio stream contained zero frames".to_string());
    }

    if !(4_000..=384_000).contains(&src_rate) {
        return Err(format!(
            "Unsupported or malformed audio sample rate: {src_rate} Hz"
        ));
    }
    let final_frames = if src_rate != target_rate {
        resample_hermite(&frames, src_rate, target_rate)
    } else {
        frames
    };

    Ok(AudioBuffer {
        sample_rate: target_rate,
        frames: final_frames,
        looping_hint: false,
    })
}

/// 4-point Catmull-Rom / Hermite stereo resampler.
pub fn resample_hermite(src: &[AudioFrame], src_rate: u32, dst_rate: u32) -> Vec<AudioFrame> {
    if src.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return src.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = (((src.len() as f64) / ratio).ceil() as usize)
        .clamp(1, MAX_DECODED_FRAMES);
    let mut out = Vec::with_capacity(out_len);
    let last = src.len() - 1;

    let hermite = |y0: f32, y1: f32, y2: f32, y3: f32, t: f32| -> f32 {
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * t + c2) * t + c1) * t + c0
    };

    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let i0 = idx.saturating_sub(1);
        let i1 = idx;
        let i2 = (idx + 1).min(last);
        let i3 = (idx + 2).min(last);
        let l = hermite(src[i0].left, src[i1].left, src[i2].left, src[i3].left, frac);
        let r = hermite(
            src[i0].right,
            src[i1].right,
            src[i2].right,
            src[i3].right,
            frac,
        );
        out.push(AudioFrame::new(l, r).sanitize());
    }
    out
}

/// Pure Rust RIFF WAVE 16-bit PCM stereo encoder (for `splax audio bounce` & offline verification).
pub fn encode_wav_pcm16(frames: &[AudioFrame], sample_rate: u32) -> Vec<u8> {
    let sr = if sample_rate >= 8_000 {
        sample_rate
    } else {
        DEFAULT_MIX_RATE
    };
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = sr * block_align as u32;
    let data_bytes: u32 = (frames.len().saturating_mul(block_align as usize))
        .min(u32::MAX as usize - 44) as u32;
    let riff_size: u32 = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    let max_frames = (data_bytes / block_align as u32) as usize;
    for f in frames.iter().take(max_frames) {
        let s = f.sanitize();
        let l = (s.left.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (s.right.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

/// Write a stereo `AudioFrame` buffer to disk as a 16-bit PCM `.wav` file.
pub fn write_wav_file(path: &Path, frames: &[AudioFrame], sample_rate: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    let wav = encode_wav_pcm16(frames, sample_rate);
    std::fs::write(path, wav).map_err(|e| format!("Failed to write '{}': {e}", path.display()))
}

/// Compute overall RMS and high-frequency (> 1.8 kHz) energy metrics for automated audio assertions.
#[derive(Copy, Clone, Debug, Default)]
pub struct AudioEnergyMetrics {
    pub rms_left: f32,
    pub rms_right: f32,
    pub rms_total: f32,
    pub peak: f32,
    /// Approximate high-frequency energy via 1st-order difference filter (sensitive to occlusion LPF!).
    pub high_freq_rms: f32,
}

pub fn measure_energy(frames: &[AudioFrame]) -> AudioEnergyMetrics {
    if frames.is_empty() {
        return AudioEnergyMetrics::default();
    }
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut sum_hf = 0.0_f64;
    let mut peak = 0.0_f32;
    let mut prev_m = 0.0_f32;
    for f in frames {
        let s = f.sanitize();
        sum_l += (s.left as f64) * (s.left as f64);
        sum_r += (s.right as f64) * (s.right as f64);
        peak = peak.max(s.left.abs()).max(s.right.abs());
        let mono = 0.5 * (s.left + s.right);
        let diff = mono - prev_m;
        prev_m = mono;
        sum_hf += (diff as f64) * (diff as f64);
    }
    let n = frames.len() as f64;
    let rms_left = (sum_l / n).sqrt() as f32;
    let rms_right = (sum_r / n).sqrt() as f32;
    let rms_total = ((sum_l + sum_r) / (2.0 * n)).sqrt() as f32;
    let high_freq_rms = (sum_hf / n).sqrt() as f32;
    AudioEnergyMetrics {
        rms_left,
        rms_right,
        rms_total,
        peak,
        high_freq_rms,
    }
}

/// Pure Rust RGBA8 stereo waveform + log-frequency spectrogram renderer for visual verification.
/// Upper half: Left (cyan) & Right (gold) time-domain waveforms with gridlines & optional vertical markers.
/// Lower half: Short-time DFT spectrogram heatmap (80 Hz -> 14 kHz, inferno-inspired palette).
pub fn render_waveform_spectrum_rgba8(
    frames: &[AudioFrame],
    sample_rate: u32,
    width: u32,
    height: u32,
    marker_fractions: &[f32],
) -> Vec<u8> {
    let w = width.clamp(128, 2048) as usize;
    let h = height.clamp(128, 1200) as usize;
    let mut rgba = vec![0u8; w * h * 4];

    // Dark studio slate background
    for px in rgba.chunks_exact_mut(4) {
        px[0] = 14;
        px[1] = 18;
        px[2] = 28;
        px[3] = 255;
    }

    let set_px = |buf: &mut [u8], x: usize, y: usize, col: [u8; 4]| {
        if x < w && y < h {
            let idx = (y * w + x) * 4;
            buf[idx..idx + 4].copy_from_slice(&col);
        }
    };

    let split_y = h / 2;
    // Horizontal divider & centerlines
    for x in 0..w {
        set_px(&mut rgba, x, split_y, [68, 86, 118, 255]);
        set_px(&mut rgba, x, split_y / 2, [30, 42, 62, 255]);
    }
    if frames.is_empty() {
        return rgba;
    }

    // 1. Upper half: Stereo waveform (Left = cyan-teal, Right = warm amber)
    let wave_h = split_y.saturating_sub(12);
    let mid_l = wave_h / 4 + 6;
    let mid_r = (wave_h * 3) / 4 + 6;
    let amp_h = (wave_h / 4).saturating_sub(4).max(8) as f32;
    let spp = (frames.len() as f32 / w as f32).max(1.0);

    for x in 0..w {
        let s0 = ((x as f32 * spp) as usize).min(frames.len() - 1);
        let s1 = (((x + 1) as f32 * spp) as usize).clamp(s0 + 1, frames.len());
        let (mut min_l, mut max_l) = (0.0_f32, 0.0_f32);
        let (mut min_r, mut max_r) = (0.0_f32, 0.0_f32);
        for f in &frames[s0..s1] {
            min_l = min_l.min(f.left);
            max_l = max_l.max(f.left);
            min_r = min_r.min(f.right);
            max_r = max_r.max(f.right);
        }
        let y0_l = (mid_l as f32 - max_l.clamp(-1.0, 1.0) * amp_h).round() as usize;
        let y1_l = (mid_l as f32 - min_l.clamp(-1.0, 1.0) * amp_h).round() as usize;
        for y in y0_l.min(y1_l)..=y0_l.max(y1_l) {
            set_px(&mut rgba, x, y, [72, 224, 244, 255]);
        }
        let y0_r = (mid_r as f32 - max_r.clamp(-1.0, 1.0) * amp_h).round() as usize;
        let y1_r = (mid_r as f32 - min_r.clamp(-1.0, 1.0) * amp_h).round() as usize;
        for y in y0_r.min(y1_r)..=y0_r.max(y1_r) {
            set_px(&mut rgba, x, y, [250, 192, 74, 255]);
        }
    }

    // 2. Lower half: Log-spaced Goertzel spectrogram (48 frequency bands, 80 Hz -> 14 kHz)
    let spec_y0 = split_y + 4;
    let spec_h = h.saturating_sub(spec_y0 + 4);
    let bands = 48usize;
    let sr = sample_rate.max(8_000) as f32;
    let win_len = 256usize;
    let cols = (w / 4).max(16);

    let mut band_freqs = Vec::with_capacity(bands);
    let f_min = 80.0_f32;
    let f_max = (sr * 0.42).min(14_000.0);
    for b in 0..bands {
        let frac = b as f32 / (bands - 1) as f32;
        band_freqs.push(f_min * (f_max / f_min).powf(frac));
    }

    let hann: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / win_len as f32).cos()))
        .collect();

    for c in 0..cols {
        let center = (c as f32 / cols as f32 * frames.len() as f32) as usize;
        let start = center.saturating_sub(win_len / 2);
        let x0 = (c * w) / cols;
        let x1 = (((c + 1) * w) / cols).min(w);
        for (b, &freq) in band_freqs.iter().enumerate() {
            let omega = std::f32::consts::TAU * freq / sr;
            let coeff = 2.0 * omega.cos();
            let (mut s1, mut s2) = (0.0_f32, 0.0_f32);
            for k in 0..win_len {
                let idx = (start + k).min(frames.len() - 1);
                let sample = 0.5 * (frames[idx].left + frames[idx].right) * hann[k];
                let s0 = sample + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
            let mag = (power.sqrt() / (win_len as f32 * 0.25)).max(1e-6);
            let db = (20.0 * mag.log10()).clamp(-60.0, 0.0);
            let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
            let col = heatmap_color(norm);

            let yb0 = spec_y0 + ((bands - 1 - b) * spec_h) / bands;
            let yb1 = (spec_y0 + ((bands - b) * spec_h) / bands).min(h);
            for y in yb0..yb1 {
                for x in x0..x1 {
                    set_px(&mut rgba, x, y, col);
                }
            }
        }
    }

    // 3. Draw vertical timeline phase markers (e.g., Occluded -> Portal Open -> Unoccluded)
    for &mf in marker_fractions {
        if mf.is_finite() && (0.0..=1.0).contains(&mf) {
            let mx = ((mf * (w as f32 - 1.0)).round() as usize).min(w - 1);
            for y in 0..h {
                if (y / 4) % 2 == 0 {
                    set_px(&mut rgba, mx, y, [255, 110, 130, 255]);
                    if mx + 1 < w {
                        set_px(&mut rgba, mx + 1, y, [255, 110, 130, 255]);
                    }
                }
            }
        }
    }

    rgba
}

fn heatmap_color(t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    // Deep indigo -> magenta -> fiery orange -> bright yellow-white
    let (r, g, b) = if t < 0.33 {
        let u = t / 0.33;
        (16.0 + 115.0 * u, 14.0 + 24.0 * u, 38.0 + 108.0 * u)
    } else if t < 0.66 {
        let u = (t - 0.33) / 0.33;
        (131.0 + 112.0 * u, 38.0 + 84.0 * u, 146.0 - 94.0 * u)
    } else {
        let u = (t - 0.66) / 0.34;
        (243.0 + 12.0 * u, 122.0 + 130.0 * u, 52.0 + 165.0 * u)
    };
    [r as u8, g as u8, b as u8, 255]
}
