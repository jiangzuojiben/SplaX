//! Runtime bridge for `VideoSourceComp`, direct light video/image URIs, and `DynamicTexturePool`.
//! Handles deterministic image sequences, animated PNG/WebP frames, real-time streaming `ffmpeg`
//! raw RGBA pipe decoding, and offscreen RTT `UiCanvasComp` batch syncing.

use crate::ui_bridge::build_dirty_world_ui_rtt_batches;
use engine_assets::asset_server::AssetServer;
use engine_render_config::render_ext::VideoSourceKind;
use engine_ecs::components::{
    EffectiveActive, EntityId, RectLightComp, SpotLightComp, VideoSourceComp,
};
use engine_ecs::world::GameWorld;
use engine_render::dynamic_textures::normalize_slot_name;
use engine_render::pipeline::SplatRenderer;
use image::AnimationDecoder;
use std::collections::{HashMap, HashSet};

#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

#[cfg(not(target_arch = "wasm32"))]
const STREAM_VIDEO_DIM: u32 = 512;

#[cfg(not(target_arch = "wasm32"))]
struct FfmpegStreamState {
    latest_frame_idx: u32,
    latest_pixels: Option<Vec<u8>>,
    ended: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct FfmpegStreamHandle {
    width: u32,
    height: u32,
    target_frame: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<FfmpegStreamState>>,
    child: Arc<Mutex<Option<std::process::Child>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for FfmpegStreamHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut ch) = guard.take() {
                let _ = ch.kill();
                let _ = ch.wait();
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl FfmpegStreamHandle {
    fn spawn(path: &std::path::Path, fps: f32, looping: bool) -> Result<Self, String> {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.arg("-v").arg("error");
        if looping {
            cmd.arg("-stream_loop").arg("-1");
        }
        cmd.args([
            "-i",
            &path.to_string_lossy(),
            "-vf",
            &format!("scale={STREAM_VIDEO_DIM}:{STREAM_VIDEO_DIM}:flags=bilinear,fps={:.2}", fps.clamp(1.0, 60.0)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg stdout pipe missing".to_string())?;

        let target_frame = Arc::new(AtomicU32::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(FfmpegStreamState {
            latest_frame_idx: u32::MAX,
            latest_pixels: None,
            ended: false,
        }));
        let child_arc = Arc::new(Mutex::new(Some(child)));

        let tf_bg = Arc::clone(&target_frame);
        let stop_bg = Arc::clone(&stop);
        let state_bg = Arc::clone(&state);
        let frame_bytes = (STREAM_VIDEO_DIM * STREAM_VIDEO_DIM * 4) as usize;

        std::thread::Builder::new()
            .name("splax-ffmpeg-stream".into())
            .spawn(move || {
                let mut buf = vec![0u8; frame_bytes];
                let mut decoded_idx: u32 = 0;
                while !stop_bg.load(Ordering::Relaxed) {
                    let want = tf_bg.load(Ordering::Relaxed);
                    if decoded_idx > want {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        continue;
                    }
                    if stdout.read_exact(&mut buf).is_err() {
                        if let Ok(mut st) = state_bg.lock() {
                            st.ended = true;
                        }
                        break;
                    }
                    // Publish frame when we catch up to `want` (or on frame 0)
                    let cur_want = tf_bg.load(Ordering::Relaxed);
                    if decoded_idx >= cur_want || decoded_idx == 0 {
                        if let Ok(mut st) = state_bg.lock() {
                            st.latest_frame_idx = decoded_idx;
                            st.latest_pixels = Some(buf.clone());
                        }
                    }
                    decoded_idx = decoded_idx.saturating_add(1);
                }
            })
            .map_err(|e| format!("ffmpeg reader thread failed: {e}"))?;

        Ok(Self {
            width: STREAM_VIDEO_DIM,
            height: STREAM_VIDEO_DIM,
            target_frame,
            stop,
            state,
            child: child_arc,
        })
    }

    fn poll_frame(&self, want_frame: u32) -> Option<(u32, u32, u32, Vec<u8>)> {
        self.target_frame.store(want_frame, Ordering::Relaxed);
        let mut st = self.state.lock().ok()?;
        let pixels = st.latest_pixels.take()?;
        Some((self.width, self.height, st.latest_frame_idx, pixels))
    }
}

#[derive(Default)]
pub struct VideoPlaybackCache {
    pub(crate) last_uploaded_frame: HashMap<(u64, String), u32>,
    animated_frames: HashMap<String, Vec<(u32, u32, Vec<u8>)>>,
    #[cfg(not(target_arch = "wasm32"))]
    ffmpeg_streams: HashMap<String, FfmpegStreamHandle>,
    ffmpeg_unavailable_logged: HashSet<String>,
    /// Loaded static image URIs already cached in `DynamicTexturePool`.
    static_light_image_slots: HashMap<String, String>,
    /// Elapsed playback time for direct light video URIs (not backed by a `VideoSourceComp`).
    direct_video_time: f32,
    /// Per-slot RTT UI state cache (`slot_key -> (canvas_hash, pre_render_gen, pre_render_content_ver)`)
    /// so unchanged RTT UI canvases skip re-rendering and avoid 60 Hz 10-level GPU mipmap regens.
    last_ui_rtt_state: HashMap<String, (u64, u64, u64)>,
}

impl VideoPlaybackCache {
    pub fn clear_transient(&mut self) {
        self.last_uploaded_frame.clear();
        self.last_ui_rtt_state.clear();
    }

    pub fn clear_for_scene(&mut self) {
        self.last_uploaded_frame.clear();
        self.animated_frames.clear();
        #[cfg(not(target_arch = "wasm32"))]
        self.ffmpeg_streams.clear();
        self.ffmpeg_unavailable_logged.clear();
        self.static_light_image_slots.clear();
        self.direct_video_time = 0.0;
        self.last_ui_rtt_state.clear();
    }
}

fn format_sequence_uri(pattern: &str, index: u32) -> String {
    if pattern.contains("{:04}") {
        pattern.replace("{:04}", &format!("{index:04}"))
    } else if pattern.contains("{:03}") {
        pattern.replace("{:03}", &format!("{index:03}"))
    } else if pattern.contains("{:02}") {
        pattern.replace("{:02}", &format!("{index:02}"))
    } else if pattern.contains("{index}") {
        pattern.replace("{index}", &index.to_string())
    } else if pattern.contains("{}") {
        pattern.replace("{}", &index.to_string())
    } else {
        pattern.to_string()
    }
}

fn decode_animated_frames(bytes: &[u8]) -> Option<Vec<(u32, u32, Vec<u8>)>> {
    if let Ok(png) = image::codecs::png::PngDecoder::new(std::io::Cursor::new(bytes)) {
        if png.is_apng().unwrap_or(false) {
            if let Ok(apng) = png.apng() {
                let mut out = Vec::new();
                for f in apng.into_frames().flatten() {
                    let buf = f.into_buffer();
                    let (w, h) = buf.dimensions();
                    out.push((w, h, buf.into_raw()));
                }
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
    }
    if let Ok(webp) = image::codecs::webp::WebPDecoder::new(std::io::Cursor::new(bytes)) {
        if webp.has_animation() {
            let mut out = Vec::new();
            for f in webp.into_frames().flatten() {
                let buf = f.into_buffer();
                let (w, h) = buf.dimensions();
                out.push((w, h, buf.into_raw()));
            }
            if !out.is_empty() {
                return Some(out);
            }
        }
    }
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some(vec![(w, h, rgba.into_raw())])
}

#[cfg(not(target_arch = "wasm32"))]
fn pump_ffmpeg_stream(
    assets: &AssetServer,
    uri: &str,
    fps: f32,
    looping: bool,
    frame_idx: u32,
    cache: &mut VideoPlaybackCache,
) -> Option<(u32, u32, u32, Vec<u8>)> {
    if cache.ffmpeg_unavailable_logged.contains(uri) {
        return None;
    }
    if !cache.ffmpeg_streams.contains_key(uri) {
        let path = assets.resolve_uri_path(uri);
        if !path.is_file() {
            return None;
        }
        match FfmpegStreamHandle::spawn(&path, fps, looping) {
            Ok(handle) => {
                cache.ffmpeg_streams.insert(uri.to_string(), handle);
            }
            Err(err) => {
                cache.ffmpeg_unavailable_logged.insert(uri.to_string());
                log::warn!("VideoSourceComp streaming ffmpeg unavailable for '{uri}': {err}");
                return None;
            }
        }
    }
    cache.ffmpeg_streams.get(uri)?.poll_frame(frame_idx)
}

#[cfg(target_arch = "wasm32")]
fn pump_ffmpeg_stream(
    _assets: &AssetServer,
    _uri: &str,
    _fps: f32,
    _looping: bool,
    _frame_idx: u32,
    _cache: &mut VideoPlaybackCache,
) -> Option<(u32, u32, u32, Vec<u8>)> {
    None
}

fn is_video_file_uri(uri: &str) -> bool {
    let lower = uri.trim().to_ascii_lowercase();
    lower.ends_with(".mp4")
        || lower.ends_with(".mov")
        || lower.ends_with(".webm")
        || lower.ends_with(".mkv")
        || lower.ends_with(".avi")
        || lower.ends_with(".gif")
}

fn is_animated_image_uri(uri: &str) -> bool {
    let lower = uri.trim().to_ascii_lowercase();
    lower.ends_with(".webp") || lower.ends_with(".apng")
}

fn hash_uri_slot(uri: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    uri.hash(&mut h);
    format!("__light_tex_{:016x}", h.finish())
}

#[allow(clippy::too_many_arguments)]
pub fn sync_dynamic_textures_and_videos(
    world: &mut GameWorld,
    assets: &AssetServer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    cache: &mut VideoPlaybackCache,
    dt: f32,
    advance_time: bool,
) {
    if advance_time && dt > 0.0 {
        cache.direct_video_time = (cache.direct_video_time + dt).max(0.0);
    }

    // 1. Advance and pump VideoSourceComp slots into DynamicTexturePool via sparse hecs query.
    let mut video_entities: Vec<(EntityId, engine_ecs::hecs::Entity)> = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &VideoSourceComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, _))| eff.0.then_some((id, e)))
        .collect();
    video_entities.sort_unstable_by_key(|(id, _)| id.0);
    for (id, e) in video_entities {
        let Ok(mut vs) = world.ecs.get::<&mut VideoSourceComp>(e) else {
            continue;
        };
        let slot = normalize_slot_name(&vs.target_slot).trim().to_string();
        if slot.is_empty() {
            continue;
        }
        if advance_time && vs.playing && dt > 0.0 {
            vs.playback_time = (vs.playback_time + dt * vs.speed.max(0.0)).max(0.0);
        }
        let playback_time = vs.playback_time.max(0.0);
        match vs.source.clone() {
            VideoSourceKind::ImageSequence {
                uri_pattern,
                frame_count,
                fps,
                looping,
            } => {
                if uri_pattern.trim().is_empty() {
                    continue;
                }
                let count = frame_count.max(1);
                let raw_idx = (playback_time * fps.max(0.1)).floor() as u32;
                let frame_idx = if looping {
                    raw_idx % count
                } else {
                    raw_idx.min(count - 1)
                };
                let key = (id.0, slot.clone());
                if cache.last_uploaded_frame.get(&key) == Some(&frame_idx)
                    && renderer.dynamic_textures().contains(&slot)
                {
                    continue;
                }
                let candidate0 = format_sequence_uri(&uri_pattern, frame_idx);
                let bytes = assets
                    .read_raw_uri_bytes(&candidate0)
                    .or_else(|_| assets.read_raw_uri_bytes(&format_sequence_uri(&uri_pattern, frame_idx + 1)));
                if let Ok(data) = bytes {
                    if renderer
                        .dynamic_textures_mut()
                        .load_image_bytes(device, queue, &slot, &data, false)
                        .is_ok()
                    {
                        cache.last_uploaded_frame.insert(key, frame_idx);
                    }
                }
            }
            VideoSourceKind::AnimatedImage { uri, fps, looping } => {
                if uri.trim().is_empty() {
                    continue;
                }
                if !cache.animated_frames.contains_key(&uri) {
                    if let Ok(bytes) = assets.read_raw_uri_bytes(&uri) {
                        if let Some(frames) = decode_animated_frames(&bytes) {
                            cache.animated_frames.insert(uri.clone(), frames);
                        }
                    }
                }
                let Some(frames) = cache.animated_frames.get(&uri) else {
                    continue;
                };
                if frames.is_empty() {
                    continue;
                }
                let count = frames.len() as u32;
                let raw_idx = (playback_time * fps.max(0.1)).floor() as u32;
                let frame_idx = if looping {
                    raw_idx % count
                } else {
                    raw_idx.min(count - 1)
                };
                let key = (id.0, slot.clone());
                if cache.last_uploaded_frame.get(&key) == Some(&frame_idx)
                    && renderer.dynamic_textures().contains(&slot)
                {
                    continue;
                }
                let (w, h, ref pixels) = frames[frame_idx as usize];
                if renderer
                    .dynamic_textures_mut()
                    .upload_rgba8(device, queue, &slot, w, h, true, pixels)
                    .is_ok()
                {
                    cache.last_uploaded_frame.insert(key, frame_idx);
                }
            }
            VideoSourceKind::FfmpegFile { uri, fps, looping } => {
                if uri.trim().is_empty() {
                    continue;
                }
                let frame_idx = (playback_time * fps.max(0.1)).floor() as u32;
                let key = (id.0, slot.clone());
                if let Some((w, h, decoded_idx, pixels)) =
                    pump_ffmpeg_stream(assets, &uri, fps, looping, frame_idx, cache)
                {
                    if cache.last_uploaded_frame.get(&key) != Some(&decoded_idx)
                        || !renderer.dynamic_textures().contains(&slot)
                    {
                        if renderer
                            .dynamic_textures_mut()
                            .upload_rgba8(device, queue, &slot, w, h, true, &pixels)
                            .is_ok()
                        {
                            cache.last_uploaded_frame.insert(key, decoded_idx);
                        }
                    }
                }
            }
            VideoSourceKind::WebVideoElement { .. } => {
                // Pumped directly from browser DOM `<video>` via `queue.copy_external_image_to_texture` in `splax-player-web`.
            }
        }
    }

    // 2. Resolve direct `RectLightComp.texture_uri` & `SpotLightComp.cookie_uri` assets (static images,
    //    animated GIF/WebP/APNG, streaming MP4/WebM, or `dyn://` slots) via sparse hecs queries!
    let mut light_uri_to_slot: HashMap<String, String> = HashMap::new();
    let mut keyed_uris: Vec<(u64, u8, String)> = Vec::new();
    for (_, (&id, &eff, rl, vs_opt)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &RectLightComp, Option<&VideoSourceComp>)>()
        .iter()
    {
        if !eff.0 {
            continue;
        }
        let u = rl.texture_uri.trim();
        if !u.is_empty() {
            keyed_uris.push((id.0, 0, u.to_string()));
        } else if let Some(vs) = vs_opt {
            let s = vs.target_slot.trim();
            if !s.is_empty() {
                keyed_uris.push((id.0, 0, format!("dyn://{s}")));
            }
        }
    }
    for (_, (&id, &eff, sl, vs_opt)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &SpotLightComp, Option<&VideoSourceComp>)>()
        .iter()
    {
        if !eff.0 {
            continue;
        }
        let u = sl.cookie_uri.trim();
        if !u.is_empty() {
            keyed_uris.push((id.0, 1, u.to_string()));
        } else if let Some(vs) = vs_opt {
            let s = vs.target_slot.trim();
            if !s.is_empty() {
                keyed_uris.push((id.0, 1, format!("dyn://{s}")));
            }
        }
    }
    keyed_uris.sort_unstable_by_key(|&(id, ord, _)| (id, ord));
    let pending_uris: Vec<String> = keyed_uris.into_iter().map(|(_, _, u)| u).collect();

    for raw_uri in pending_uris {
        if light_uri_to_slot.contains_key(&raw_uri) {
            continue;
        }
        if let Some(dyn_slot) = raw_uri.strip_prefix("dyn://") {
            let clean = dyn_slot.trim().to_string();
            if !clean.is_empty() {
                light_uri_to_slot.insert(raw_uri, clean);
            }
            continue;
        }
        // Bare slot name (no path separator and no file extension) maps directly to DynamicTexturePool
        if !raw_uri.contains('/') && !raw_uri.contains('\\') && !raw_uri.contains('.') {
            light_uri_to_slot.insert(raw_uri.clone(), raw_uri);
            continue;
        }

        let slot = hash_uri_slot(&raw_uri);
        if is_video_file_uri(&raw_uri) {
            let fps = 24.0f32;
            let frame_idx = (cache.direct_video_time * fps).floor() as u32;
            if let Some((w, h, decoded_idx, pixels)) =
                pump_ffmpeg_stream(assets, &raw_uri, fps, true, frame_idx, cache)
            {
                let key = (0u64, slot.clone());
                if cache.last_uploaded_frame.get(&key) != Some(&decoded_idx)
                    || !renderer.dynamic_textures().contains(&slot)
                {
                    if renderer
                        .dynamic_textures_mut()
                        .upload_rgba8(device, queue, &slot, w, h, true, &pixels)
                        .is_ok()
                    {
                        cache.last_uploaded_frame.insert(key, decoded_idx);
                    }
                }
            }
            if renderer.dynamic_textures().contains(&slot) {
                light_uri_to_slot.insert(raw_uri, slot);
            }
        } else if is_animated_image_uri(&raw_uri) {
            if !cache.animated_frames.contains_key(&raw_uri) {
                if let Ok(bytes) = assets.read_raw_uri_bytes(&raw_uri) {
                    if let Some(frames) = decode_animated_frames(&bytes) {
                        cache.animated_frames.insert(raw_uri.clone(), frames);
                    }
                }
            }
            if let Some(frames) = cache.animated_frames.get(&raw_uri) {
                if !frames.is_empty() {
                    let frame_idx = ((cache.direct_video_time * 15.0).floor() as u32) % (frames.len() as u32);
                    let key = (0u64, slot.clone());
                    if cache.last_uploaded_frame.get(&key) != Some(&frame_idx)
                        || !renderer.dynamic_textures().contains(&slot)
                    {
                        let (w, h, ref pixels) = frames[frame_idx as usize];
                        if renderer
                            .dynamic_textures_mut()
                            .upload_rgba8(device, queue, &slot, w, h, true, pixels)
                            .is_ok()
                        {
                            cache.last_uploaded_frame.insert(key, frame_idx);
                        }
                    }
                    if renderer.dynamic_textures().contains(&slot) {
                        light_uri_to_slot.insert(raw_uri, slot);
                    }
                }
            }
        } else {
            // Static image URI -> load once into persistent DynamicTexturePool slot
            if !cache.static_light_image_slots.contains_key(&raw_uri)
                || !renderer.dynamic_textures().contains(&slot)
            {
                if let Ok(bytes) = assets.read_raw_uri_bytes(&raw_uri) {
                    if renderer
                        .dynamic_textures_mut()
                        .load_image_bytes(device, queue, &slot, &bytes, true)
                        .is_ok()
                    {
                        cache.static_light_image_slots.insert(raw_uri.clone(), slot.clone());
                    }
                }
            }
            if renderer.dynamic_textures().contains(&slot) {
                light_uri_to_slot.insert(raw_uri, slot);
            }
        }
    }
    renderer.set_light_texture_uri_map(light_uri_to_slot);

    // 3. Collect dirty offscreen-RTT UiCanvasComp batches (skipping unchanged slots to avoid 60 Hz mipmap regens).
    let rtt_batches = build_dirty_world_ui_rtt_batches(
        world,
        &mut cache.last_ui_rtt_state,
        renderer.dynamic_textures(),
    );
    renderer.set_ui_rtt_batches(rtt_batches);
}
