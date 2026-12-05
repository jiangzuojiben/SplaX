//! Live async screen recorder (`start`/`status`/`stop`) and deterministic frame-by-frame clip recorder
//! (`record_clip_deterministic`) integrated directly into `EngineHost`.

use crate::host::EngineHost;
use engine_core::render_settings::DebugView;
use engine_render::recorder::{
    CapturedFrame, RecordingEncodeOptions, RecordingFormat, RecordingManifest, finalize_recording,
    preflight_format,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Options for starting an asynchronous real-time live recording session (`engine.render_record_start`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveRecordStartOptions {
    pub out: PathBuf,
    #[serde(default)]
    pub format: Option<RecordingFormat>,
    #[serde(default = "default_record_fps")]
    pub fps: f32,
    #[serde(default)]
    pub scale: Option<u32>,
    #[serde(default)]
    pub pass: Option<DebugView>,
    /// Safety cap on captured frames before auto-finalizing (default: 1800, 0 = unlimited).
    #[serde(default = "default_max_frames")]
    pub max_frames: u32,
    /// Optional auto-stop duration limit in seconds.
    #[serde(default)]
    pub max_duration: Option<f32>,
    /// Also persist individual `frame_XXXXXX.png` files + `recording_manifest.json`.
    #[serde(default)]
    pub keep_frames: bool,
    /// Optional Contact Sheet PNG column count.
    #[serde(default)]
    pub sheet_cols: Option<u32>,
    /// Optional explicit path to `ffmpeg` executable.
    #[serde(default)]
    pub ffmpeg_bin: Option<PathBuf>,
}

/// Options for a deterministic synchronous clip capture (`engine.render_record_clip` & offline CLI).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipRecordOptions {
    pub out: PathBuf,
    #[serde(default)]
    pub format: Option<RecordingFormat>,
    #[serde(default = "default_record_fps")]
    pub fps: f32,
    /// Explicit frame count to capture (overrides `duration` when specified).
    #[serde(default)]
    pub frames: Option<u32>,
    /// Clip duration in seconds (default 2.0s when `frames` is omitted).
    #[serde(default)]
    pub duration: Option<f32>,
    /// Optional target width (overrides viewport width for this clip; restored afterwards).
    #[serde(default)]
    pub width: Option<u32>,
    /// Optional target height (overrides viewport height for this clip; restored afterwards).
    #[serde(default)]
    pub height: Option<u32>,
    /// Pixel upscale factor (1..=8).
    #[serde(default)]
    pub scale: Option<u32>,
    /// Optional DebugView pass override.
    #[serde(default)]
    pub pass: Option<DebugView>,
    /// Enter Play mode automatically if currently in Edit mode (restores Edit mode afterwards).
    #[serde(default)]
    pub play: bool,
    /// Warmup frame flushes before frame 1 for GI / exposure convergence.
    #[serde(default = "default_warmup")]
    pub warmup: u32,
    /// Optional smooth camera yaw orbit in degrees across the clip (e.g. `360.0` for a turntable clip).
    #[serde(default)]
    pub orbit_deg: f32,
    /// Also keep PNG frames + `recording_manifest.json` alongside `.gif` / `.apng` / `.mp4`.
    #[serde(default)]
    pub keep_frames: bool,
    /// Optional Contact Sheet PNG column count.
    #[serde(default)]
    pub sheet_cols: Option<u32>,
    /// Optional synchronized offline-mixed stereo WAV audio sidecar (also muxed into ffmpeg video formats).
    #[serde(default)]
    pub audio_wav: Option<PathBuf>,
    /// Optional explicit path to `ffmpeg` executable.
    #[serde(default)]
    pub ffmpeg_bin: Option<PathBuf>,
}

fn default_record_fps() -> f32 {
    20.0
}

fn default_max_frames() -> u32 {
    1800
}

fn default_warmup() -> u32 {
    2
}

/// Live status snapshot returned by `engine.render_record_status`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingStatus {
    pub active: bool,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<RecordingFormat>,
    pub fps: f32,
    pub captured_frames: u32,
    pub elapsed_sec: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_result: Option<RecordingManifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

struct ActiveLiveRecording {
    opts: LiveRecordStartOptions,
    format: RecordingFormat,
    fps: f32,
    scale: u32,
    started_at: engine_core::time::Instant,
    last_capture_at: Option<engine_core::time::Instant>,
    frames: Vec<CapturedFrame>,
    saved_debug_view: Option<DebugView>,
}

/// Host-owned live screen recording state machine (zero overhead when idle).
#[derive(Default)]
pub struct ScreenRecorder {
    active: Option<ActiveLiveRecording>,
    last_result: Option<RecordingManifest>,
    last_error: Option<String>,
}

impl ScreenRecorder {
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }
}

impl EngineHost {
    /// Start an asynchronous real-time screen recording session on a live `EngineHost`.
    /// Frames are sampled in `post_render_capture` right after each submitted Studio/Player frame.
    pub fn start_screen_recording(
        &mut self,
        opts: LiveRecordStartOptions,
    ) -> Result<RecordingStatus, String> {
        if self.screen_recorder.active.is_some() {
            return Err(
                "A screen recording is already in progress; call `render record stop` first."
                    .into(),
            );
        }
        let format = opts
            .format
            .unwrap_or_else(|| RecordingFormat::infer_from_path(&opts.out));
        preflight_format(format, opts.ffmpeg_bin.as_deref())?;

        let fps = opts.fps.clamp(1.0, 120.0);
        let scale = opts
            .scale
            .unwrap_or(self.state.settings.pixel_scale)
            .clamp(1, 8);
        let saved_debug_view = if let Some(dv) = opts.pass {
            let prev = self.state.settings.debug_view;
            self.state.settings.debug_view = dv;
            Some(prev)
        } else {
            None
        };

        self.screen_recorder.last_error = None;
        self.screen_recorder.active = Some(ActiveLiveRecording {
            opts,
            format,
            fps,
            scale,
            started_at: engine_core::time::Instant::now(),
            last_capture_at: None,
            frames: Vec::new(),
            saved_debug_view,
        });
        Ok(self.screen_recording_status())
    }

    /// Query live recording status (active progress or last completed recording manifest/error).
    pub fn screen_recording_status(&self) -> RecordingStatus {
        if let Some(ref rec) = self.screen_recorder.active {
            RecordingStatus {
                active: true,
                state: "recording".into(),
                output: Some(rec.opts.out.display().to_string()),
                format: Some(rec.format),
                fps: rec.fps,
                captured_frames: rec.frames.len() as u32,
                elapsed_sec: rec.started_at.elapsed().as_secs_f32(),
                max_frames: if rec.opts.max_frames > 0 {
                    Some(rec.opts.max_frames)
                } else {
                    None
                },
                max_duration: rec.opts.max_duration,
                last_result: self.screen_recorder.last_result.clone(),
                last_error: self.screen_recorder.last_error.clone(),
            }
        } else {
            let state = if self.screen_recorder.last_error.is_some() {
                "error"
            } else if self.screen_recorder.last_result.is_some() {
                "completed"
            } else {
                "idle"
            };
            RecordingStatus {
                active: false,
                state: state.into(),
                output: self
                    .screen_recorder
                    .last_result
                    .as_ref()
                    .map(|r| r.output.clone()),
                format: self
                    .screen_recorder
                    .last_result
                    .as_ref()
                    .map(|r| r.format),
                fps: self
                    .screen_recorder
                    .last_result
                    .as_ref()
                    .map(|r| r.fps)
                    .unwrap_or(0.0),
                captured_frames: self
                    .screen_recorder
                    .last_result
                    .as_ref()
                    .map(|r| r.frame_count)
                    .unwrap_or(0),
                elapsed_sec: self
                    .screen_recorder
                    .last_result
                    .as_ref()
                    .map(|r| r.duration_sec)
                    .unwrap_or(0.0),
                max_frames: None,
                max_duration: None,
                last_result: self.screen_recorder.last_result.clone(),
                last_error: self.screen_recorder.last_error.clone(),
            }
        }
    }

    /// Hook called by Studio & Player right after `queue.submit(Some(encoder.finish()))`.
    /// Captures the already-rendered virtual frame (plus UI overlay) at the target recording FPS.
    pub fn post_render_capture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let should_capture = match self.screen_recorder.active.as_ref() {
            None => return,
            Some(rec) => match rec.last_capture_at {
                None => true,
                Some(last) => last.elapsed().as_secs_f32() >= (1.0 / rec.fps),
            },
        };
        if should_capture {
            self.capture_live_recording_frame_now(device, queue);
        }
    }

    /// Unconditionally sample one frame into the active live recording (used by `post_render_capture` and deterministic tests).
    pub fn capture_live_recording_frame_now(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(scale) = self.screen_recorder.active.as_ref().map(|r| r.scale) else {
            return;
        };
        let (w, h, rgba) = self
            .renderer
            .render_resolved_rgba8_with_ui(device, queue, scale);
        let now = engine_core::time::Instant::now();
        let mut hit_limit = false;
        if let Some(ref mut rec) = self.screen_recorder.active {
            let elapsed = rec.started_at.elapsed().as_secs_f32();
            rec.last_capture_at = Some(now);
            rec.frames.push(CapturedFrame {
                width: w,
                height: h,
                time: elapsed,
                rgba,
            });
            let reached_frames =
                rec.opts.max_frames > 0 && (rec.frames.len() as u32) >= rec.opts.max_frames;
            let reached_dur = rec
                .opts
                .max_duration
                .is_some_and(|max_d| max_d > 0.0 && elapsed >= max_d);
            hit_limit = reached_frames || reached_dur;
        }
        if hit_limit {
            if let Err(err) = self.stop_screen_recording() {
                self.screen_recorder.last_error = Some(err);
            }
        }
    }

    /// Stop the active live screen recording, restore any temporary pass override, and encode output to disk.
    pub fn stop_screen_recording(&mut self) -> Result<RecordingManifest, String> {
        let Some(rec) = self.screen_recorder.active.take() else {
            if let Some(ref last) = self.screen_recorder.last_result {
                return Ok(last.clone());
            }
            return Err("No active screen recording to stop.".into());
        };
        if let Some(prev_view) = rec.saved_debug_view {
            self.state.settings.debug_view = prev_view;
        }
        let encode_opts = RecordingEncodeOptions {
            out: rec.opts.out,
            format: rec.format,
            fps: rec.fps,
            keep_frames: rec.opts.keep_frames,
            sheet_cols: rec.opts.sheet_cols,
            audio_wav: None,
            ffmpeg_bin: rec.opts.ffmpeg_bin,
        };
        match finalize_recording(&rec.frames, &encode_opts) {
            Ok(manifest) => {
                self.screen_recorder.last_error = None;
                self.screen_recorder.last_result = Some(manifest.clone());
                Ok(manifest)
            }
            Err(err) => {
                self.screen_recorder.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// Deterministically step and record a fixed-length clip (works identically in Live RPC and Offline Headless CLI!).
    pub fn record_clip_deterministic(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        opts: &ClipRecordOptions,
    ) -> Result<RecordingManifest, String> {
        let format = opts
            .format
            .unwrap_or_else(|| RecordingFormat::infer_from_path(&opts.out));
        preflight_format(format, opts.ffmpeg_bin.as_deref())?;

        let fps = opts.fps.clamp(1.0, 120.0);
        let dt = 1.0 / fps;
        let frame_count = if let Some(f) = opts.frames {
            f.clamp(1, 7200)
        } else {
            let dur = opts.duration.unwrap_or(2.0).clamp(dt, 600.0);
            ((dur * fps).ceil() as u32).clamp(1, 7200)
        };

        // Snapshot mutable state to restore cleanly after capture
        let old_view = self.state.settings.debug_view;
        let old_camera = self.state.camera.clone();
        let (old_vw, old_vh) = self.renderer.virtual_size();
        let old_pscale = self.state.settings.pixel_scale.clamp(1, 8);
        let was_playing = self.mode.is_playing();

        let sc = opts.scale.unwrap_or(old_pscale).clamp(1, 8);
        if let Some(dv) = opts.pass {
            self.state.settings.debug_view = dv;
        }

        let resized = opts.width.is_some() || opts.height.is_some();
        if resized {
            let target_w = opts.width.unwrap_or(old_vw * sc).clamp(64, 3840);
            let target_h = opts.height.unwrap_or(old_vh * sc).clamp(64, 2160);
            self.renderer
                .ensure_virtual_size(device, target_w, target_h, sc);
        }

        let entered_temp_play = opts.play && !was_playing;
        if entered_temp_play {
            self.enter_play();
        }

        // Flush pending GPU state and run optional warmup frames for GI / exposure convergence
        self.flush_pending_gpu_state(device, queue);
        for _ in 0..opts.warmup.min(16) {
            let eff_cam = self.effective_camera();
            let eff_settings = self.effective_render_settings();
            self.sync_scene_lighting(&eff_settings);
            let (v_w, v_h) = self.renderer.virtual_size();
            self.sync_ui_overlay_to_renderer(&eff_cam, v_w * sc, v_h * sc);
            let _ = self.renderer.render_frame_to_rgba8(
                device,
                queue,
                &self.pool,
                &self.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                self.elapsed_anim,
                sc,
            );
        }

        // Synchronized offline audio capture setup
        let sample_rate = self.audio.mix_rate().max(22_050);
        let samples_per_frame = ((sample_rate as f32) * dt).round().max(1.0) as usize;
        let mut all_audio_frames: Vec<engine_audio::AudioFrame> = if opts.audio_wav.is_some() {
            Vec::with_capacity(samples_per_frame * frame_count as usize)
        } else {
            Vec::new()
        };

        let base_yaw = old_camera.yaw;
        let orbit_rad = opts.orbit_deg.to_radians();
        let mut captured: Vec<CapturedFrame> = Vec::with_capacity(frame_count as usize);

        for f in 0..frame_count {
            if self.mode.is_playing() {
                self.step_sim(1, Some(dt));
                self.flush_pending_gpu_state(device, queue);
            } else {
                self.elapsed_anim += dt;
            }

            if opts.audio_wav.is_some() {
                let mut block = vec![engine_audio::AudioFrame::ZERO; samples_per_frame];
                if let Ok(mut core) = self.audio.core.lock() {
                    core.mix_block(&mut block);
                }
                all_audio_frames.extend_from_slice(&block);
            }

            if orbit_rad.abs() > 1e-5 {
                let frac = (f as f32) / (frame_count.max(1) as f32);
                self.state.camera.yaw = base_yaw + orbit_rad * frac;
            }

            let eff_cam = self.effective_camera();
            let eff_settings = self.effective_render_settings();
            self.sync_scene_lighting(&eff_settings);
            let (v_w, v_h) = self.renderer.virtual_size();
            self.sync_ui_overlay_to_renderer(&eff_cam, v_w * sc, v_h * sc);
            let anim_t = if self.mode.is_playing() {
                self.clock.sim_time
            } else {
                self.elapsed_anim
            };
            let (rw, rh, rgba) = self.renderer.render_frame_to_rgba8(
                device,
                queue,
                &self.pool,
                &self.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                anim_t,
                sc,
            );
            self.schedule.metrics.render_runs =
                self.schedule.metrics.render_runs.saturating_add(1);
            captured.push(CapturedFrame {
                width: rw,
                height: rh,
                time: (f as f32) * dt,
                rgba,
            });
        }

        // Restore host state cleanly before encoding
        if entered_temp_play {
            self.stop_play();
        }
        self.state.camera = old_camera;
        self.state.settings.debug_view = old_view;
        if resized {
            self.renderer
                .ensure_virtual_size(device, old_vw * old_pscale, old_vh * old_pscale, old_pscale);
        }

        // Write optional synchronized WAV sidecar BEFORE encoding so ffmpeg can mux it directly
        if let Some(ref wav_path) = opts.audio_wav {
            if let Some(parent) = wav_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            engine_audio::codec::write_wav_file(wav_path, &all_audio_frames, sample_rate)?;
        }

        let encode_opts = RecordingEncodeOptions {
            out: opts.out.clone(),
            format,
            fps,
            keep_frames: opts.keep_frames,
            sheet_cols: opts.sheet_cols,
            audio_wav: opts.audio_wav.clone(),
            ffmpeg_bin: opts.ffmpeg_bin.clone(),
        };
        let manifest = finalize_recording(&captured, &encode_opts)?;
        self.screen_recorder.last_error = None;
        self.screen_recorder.last_result = Some(manifest.clone());
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::context::GpuContext;

    #[test]
    fn rpc_live_recording_and_deterministic_clip_work_end_to_end() {
        let Ok(gpu) = GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            180,
            None,
        );
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        // 1. Verify RPC discovery advertises all 4 recording methods
        let disc = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "rpc.discover",
                serde_json::Value::Null,
            )
            .expect("rpc.discover");
        let methods: Vec<&str> = disc["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        for expected in [
            "engine.render_record_start",
            "engine.render_record_stop",
            "engine.render_record_status",
            "engine.render_record_clip",
        ] {
            assert!(
                methods.contains(&expected),
                "rpc.discover missing {expected}"
            );
        }

        let tmp = std::env::temp_dir().join("splax_runtime_recorder_rpc_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 2. Deterministic clip -> GIF + Contact Sheet + synchronized WAV via RPC
        let gif_out = tmp.join("orbit_clip.gif");
        let wav_out = tmp.join("orbit_clip.wav");
        let clip_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_record_clip",
                serde_json::json!({
                    "out": gif_out,
                    "fps": 12.0,
                    "frames": 4,
                    "width": 160,
                    "height": 96,
                    "scale": 1,
                    "play": true,
                    "warmup": 1,
                    "orbit_deg": 90.0,
                    "keep_frames": true,
                    "sheet_cols": 2,
                    "audio_wav": wav_out,
                }),
            )
            .expect("engine.render_record_clip should succeed");
        assert_eq!(clip_res["frame_count"].as_u64(), Some(4));
        assert_eq!(clip_res["format"].as_str(), Some("gif"));
        let gif_bytes = std::fs::read(&gif_out).expect("GIF file should exist");
        assert_eq!(&gif_bytes[0..6], b"GIF89a");
        assert_eq!(gif_bytes[gif_bytes.len() - 1], 0x3B);
        assert!(wav_out.exists(), "WAV sidecar should exist");
        assert!(
            tmp.join("orbit_clip_frames").join("frame_000004.png").exists(),
            "keep_frames should retain PNG sequence"
        );
        assert!(
            tmp.join("orbit_clip_frames").join("contact_sheet.png").exists(),
            "contact sheet should be written"
        );

        // 3. Async Live Recording (`start` -> render frames -> `status` -> `stop`) -> APNG
        let apng_out = tmp.join("live_session.apng");
        let start_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_record_start",
                serde_json::json!({
                    "out": apng_out,
                    "fps": 30.0,
                    "scale": 1,
                    "max_frames": 100
                }),
            )
            .expect("engine.render_record_start should succeed");
        assert_eq!(start_res["active"].as_bool(), Some(true));
        assert_eq!(start_res["state"].as_str(), Some("recording"));

        // Render a frame into a dummy texture to populate `renderer.extracted`, then sample 3 live frames
        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live_rec_dummy"),
            size: wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&Default::default());
        for _ in 0..3 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &dummy_view);
            gpu.queue.submit(Some(enc.finish()));
            host.capture_live_recording_frame_now(&gpu.device, &gpu.queue);
        }

        let status_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_record_status",
                serde_json::Value::Null,
            )
            .expect("engine.render_record_status");
        assert_eq!(status_res["active"].as_bool(), Some(true));
        assert_eq!(status_res["captured_frames"].as_u64(), Some(3));

        let stop_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_record_stop",
                serde_json::Value::Null,
            )
            .expect("engine.render_record_stop");
        assert_eq!(stop_res["frame_count"].as_u64(), Some(3));
        assert_eq!(stop_res["format"].as_str(), Some("apng"));
        let apng_bytes = std::fs::read(&apng_out).expect("APNG file should exist");
        assert_eq!(&apng_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(apng_bytes.windows(4).any(|w| w == b"acTL"));

        let final_status = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_record_status",
                serde_json::Value::Null,
            )
            .expect("status after stop");
        assert_eq!(final_status["active"].as_bool(), Some(false));
        assert_eq!(final_status["state"].as_str(), Some("completed"));
    }
}
