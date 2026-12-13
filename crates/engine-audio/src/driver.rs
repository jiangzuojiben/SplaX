use crate::types::{AudioFrame, DEFAULT_MIX_RATE};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Low-level hardware / offline audio driver abstraction (mirrors Godot `servers/audio/audio_driver.h`).
pub trait AudioDriver: Send {
    fn mix_rate(&self) -> u32;
    fn is_hardware(&self) -> bool;
    fn device_name(&self) -> &str;
    /// Pause real-time audio callbacks (e.g. during deterministic offline WAV capture).
    fn pause(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Resume playback after browser autoplay unlock (first user gesture) or mobile focus resume.
    fn resume(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Pulls exact `frame_count` stereo frames in offline/capture modes (no-op for live cpal thread).
    fn step_offline(&mut self, _frame_count: usize) {}
    /// Returns captured stereo PCM frames when running under `CaptureAudioDriver`.
    fn take_captured_frames(&mut self) -> Vec<AudioFrame> {
        Vec::new()
    }
}

/// Callback invoked by live `CpalAudioDriver` or deterministic `CaptureAudioDriver` to fill stereo blocks.
pub type MixCallback = Arc<Mutex<dyn FnMut(&mut [AudioFrame]) + Send>>;

/// Silent deterministic driver used in headless CI or when no hardware audio endpoint exists.
pub struct NullAudioDriver {
    mix_rate: u32,
    mixer: MixCallback,
    scratch: Vec<AudioFrame>,
}

impl NullAudioDriver {
    pub fn new(mix_rate: u32, mixer: MixCallback) -> Self {
        Self {
            mix_rate: mix_rate.max(8_000),
            mixer,
            scratch: Vec::new(),
        }
    }
}

impl AudioDriver for NullAudioDriver {
    fn mix_rate(&self) -> u32 {
        self.mix_rate
    }

    fn is_hardware(&self) -> bool {
        false
    }

    fn device_name(&self) -> &str {
        "NullAudioDriver (Silent)"
    }

    fn step_offline(&mut self, frame_count: usize) {
        if frame_count == 0 {
            return;
        }
        self.scratch.resize(frame_count, AudioFrame::ZERO);
        self.scratch.fill(AudioFrame::ZERO);
        if let Ok(mut cb) = self.mixer.lock() {
            cb(&mut self.scratch);
        }
    }
}

/// Deterministic offline audio driver recording mixed stereo frames for tests & `splax audio bounce`.
pub struct CaptureAudioDriver {
    mix_rate: u32,
    mixer: MixCallback,
    captured: Vec<AudioFrame>,
}

impl CaptureAudioDriver {
    pub fn new(mix_rate: u32, mixer: MixCallback) -> Self {
        Self {
            mix_rate: mix_rate.max(8_000),
            mixer,
            captured: Vec::new(),
        }
    }

    pub fn captured_frames(&self) -> &[AudioFrame] {
        &self.captured
    }
}

impl AudioDriver for CaptureAudioDriver {
    fn mix_rate(&self) -> u32 {
        self.mix_rate
    }

    fn is_hardware(&self) -> bool {
        false
    }

    fn device_name(&self) -> &str {
        "CaptureAudioDriver (Offline PCM)"
    }

    fn step_offline(&mut self, frame_count: usize) {
        if frame_count == 0 {
            return;
        }
        let start = self.captured.len();
        self.captured.resize(start + frame_count, AudioFrame::ZERO);
        if let Ok(mut cb) = self.mixer.lock() {
            cb(&mut self.captured[start..start + frame_count]);
        }
    }

    fn take_captured_frames(&mut self) -> Vec<AudioFrame> {
        std::mem::take(&mut self.captured)
    }
}

/// Cross-platform hardware audio output via `cpal 0.15` (WASAPI on Windows, CoreAudio on macOS, ALSA/JACK on Linux).
pub struct CpalAudioDriver {
    mix_rate: u32,
    device_name: String,
    paused: Arc<AtomicBool>,
    mixer: MixCallback,
    _stream: cpal::Stream,
}

// `cpal::Stream` on Windows/Linux/macOS is owned solely by `CpalAudioDriver` and never aliased across threads
// once constructed; wrapping behind `AudioDriver` keeps ownership strictly single-owner.
unsafe impl Send for CpalAudioDriver {}

impl CpalAudioDriver {
    /// Attempt to open the OS default output device. Returns `Err` cleanly on headless/CI machines
    /// so `AudioServer` can gracefully fall back to `NullAudioDriver`.
    pub fn try_open(mixer: MixCallback) -> Result<Self, String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "No default audio output device available".to_string())?;
        let device_name = device
            .name()
            .unwrap_or_else(|_| "Default OS Audio Device".to_string());
        let supported = device
            .default_output_config()
            .map_err(|e| format!("Failed to query default output config: {e}"))?;
        let mix_rate = supported.sample_rate().0.max(8_000);
        let channels = supported.channels().max(1) as usize;
        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();

        let err_fn = |err| {
            log::warn!("cpal audio stream error: {err}");
        };

        let paused = Arc::new(AtomicBool::new(false));
        let stream = match sample_format {
            cpal::SampleFormat::F32 => {
                let mut scratch = Vec::<AudioFrame>::new();
                let paused_cb = Arc::clone(&paused);
                let mixer_cb = Arc::clone(&mixer);
                device.build_output_stream(
                    &config,
                    move |data: &mut [f32], _| {
                        if paused_cb.load(Ordering::Acquire) {
                            data.fill(0.0);
                            return;
                        }
                        let frames = data.len() / channels;
                        scratch.resize(frames, AudioFrame::ZERO);
                        scratch.fill(AudioFrame::ZERO);
                        if let Ok(mut cb) = mixer_cb.try_lock() {
                            cb(&mut scratch);
                        }
                        for (i, frame) in scratch.iter().enumerate() {
                            let base = i * channels;
                            if channels == 1 {
                                data[base] = 0.5 * (frame.left + frame.right);
                            } else {
                                data[base] = frame.left;
                                data[base + 1] = frame.right;
                                for ch in 2..channels {
                                    data[base + ch] = 0.0;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
            }
            cpal::SampleFormat::I16 => {
                let mut scratch = Vec::<AudioFrame>::new();
                let paused_cb = Arc::clone(&paused);
                let mixer_cb = Arc::clone(&mixer);
                device.build_output_stream(
                    &config,
                    move |data: &mut [i16], _| {
                        if paused_cb.load(Ordering::Acquire) {
                            data.fill(0);
                            return;
                        }
                        let frames = data.len() / channels;
                        scratch.resize(frames, AudioFrame::ZERO);
                        scratch.fill(AudioFrame::ZERO);
                        if let Ok(mut cb) = mixer_cb.try_lock() {
                            cb(&mut scratch);
                        }
                        for (i, frame) in scratch.iter().enumerate() {
                            let base = i * channels;
                            let l = (frame.left.clamp(-1.0, 1.0) * 32767.0) as i16;
                            let r = (frame.right.clamp(-1.0, 1.0) * 32767.0) as i16;
                            if channels == 1 {
                                data[base] = ((l as i32 + r as i32) / 2) as i16;
                            } else {
                                data[base] = l;
                                data[base + 1] = r;
                                for ch in 2..channels {
                                    data[base + ch] = 0;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
            }
            cpal::SampleFormat::U16 => {
                let mut scratch = Vec::<AudioFrame>::new();
                let paused_cb = Arc::clone(&paused);
                let mixer_cb = Arc::clone(&mixer);
                device.build_output_stream(
                    &config,
                    move |data: &mut [u16], _| {
                        if paused_cb.load(Ordering::Acquire) {
                            data.fill(32768);
                            return;
                        }
                        let frames = data.len() / channels;
                        scratch.resize(frames, AudioFrame::ZERO);
                        scratch.fill(AudioFrame::ZERO);
                        if let Ok(mut cb) = mixer_cb.try_lock() {
                            cb(&mut scratch);
                        }
                        for (i, frame) in scratch.iter().enumerate() {
                            let base = i * channels;
                            let to_u16 = |s: f32| -> u16 {
                                ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16
                            };
                            if channels == 1 {
                                data[base] = to_u16(0.5 * (frame.left + frame.right));
                            } else {
                                data[base] = to_u16(frame.left);
                                data[base + 1] = to_u16(frame.right);
                                for ch in 2..channels {
                                    data[base + ch] = 32768;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                return Err(format!("Unsupported cpal output sample format: {other:?}"));
            }
        }
        .map_err(|e| format!("Failed to build cpal output stream: {e}"))?;

        stream
            .play()
            .map_err(|e| format!("Failed to start cpal audio stream: {e}"))?;

        Ok(Self {
            mix_rate,
            device_name: format!("cpal ({device_name}, {mix_rate} Hz)"),
            paused,
            mixer,
            _stream: stream,
        })
    }
}

impl AudioDriver for CpalAudioDriver {
    fn mix_rate(&self) -> u32 {
        self.mix_rate
    }

    fn is_hardware(&self) -> bool {
        true
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn pause(&mut self) -> Result<(), String> {
        self.paused.store(true, Ordering::SeqCst);
        // Synchronization barrier: wait for any in-flight callback that passed the atomic check
        // before `store(true)` to exit `mixer`, then drop the lock BEFORE pausing the OS stream.
        let _barrier = self.mixer.lock();
        drop(_barrier);
        self._stream
            .pause()
            .map_err(|e| format!("Failed to pause cpal audio stream: {e}"))
    }

    fn resume(&mut self) -> Result<(), String> {
        self.paused.store(false, Ordering::SeqCst);
        self._stream
            .play()
            .map_err(|e| format!("Failed to resume cpal audio stream: {e}"))
    }
}

/// Helper to choose `CpalAudioDriver` or fall back cleanly to `NullAudioDriver`.
pub fn open_best_hardware_or_null(mixer: MixCallback) -> Box<dyn AudioDriver> {
    match CpalAudioDriver::try_open(Arc::clone(&mixer)) {
        Ok(drv) => Box::new(drv),
        Err(reason) => {
            log::info!("Audio hardware unavailable ({reason}); using NullAudioDriver");
            Box::new(NullAudioDriver::new(DEFAULT_MIX_RATE, mixer))
        }
    }
}
