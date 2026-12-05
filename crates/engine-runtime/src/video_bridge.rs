//! Runtime bridge for `VideoSourceComp`, `TexturedSurfaceComp`, and `DynamicTexturePool`.
//! Handles deterministic image sequences, animated PNG/WebP frames, optional native `ffmpeg` extraction,
//! VFS-first static `res://` texture decoding, and per-entity `prev_model` velocity tracking.

use crate::ui_bridge::build_world_ui_rtt_batches;
use engine_assets::asset_server::AssetServer;
use engine_core::palette::srgb_u8_to_linear;
use engine_core::render_ext::VideoSourceKind;
use engine_ecs::components::{GlobalTransform, TexturedSurfaceComp, VideoSourceComp};
use engine_ecs::world::GameWorld;
use engine_render::dynamic_textures::normalize_slot_name;
use engine_render::pipeline::SplatRenderer;
use engine_render::textured_surface::SceneTexturedSurfaceItem;
use glam::Mat4;
use image::AnimationDecoder;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct VideoPlaybackCache {
    prev_models: HashMap<u64, Mat4>,
    static_uri_slots: HashMap<String, String>,
    last_uploaded_frame: HashMap<(u64, String), u32>,
    animated_frames: HashMap<String, Vec<(u32, u32, Vec<u8>)>>,
    ffmpeg_frame_cache: HashMap<(String, u32), (u32, u32, Vec<u8>)>,
    ffmpeg_unavailable_logged: HashSet<String>,
}

impl VideoPlaybackCache {
    pub fn clear_transient(&mut self) {
        self.prev_models.clear();
        self.last_uploaded_frame.clear();
    }

    pub fn clear_for_scene(&mut self) {
        self.prev_models.clear();
        self.static_uri_slots.clear();
        self.last_uploaded_frame.clear();
        self.animated_frames.clear();
        self.ffmpeg_frame_cache.clear();
        self.ffmpeg_unavailable_logged.clear();
    }
}

fn static_slot_key(uri: &str) -> String {
    format!("__res_img::{uri}")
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
fn extract_ffmpeg_frame(
    assets: &AssetServer,
    uri: &str,
    fps: f32,
    frame_idx: u32,
    cache: &mut VideoPlaybackCache,
) -> Option<(u32, u32, Vec<u8>)> {
    let key = (uri.to_string(), frame_idx);
    if let Some(hit) = cache.ffmpeg_frame_cache.get(&key) {
        return Some(hit.clone());
    }
    let path = assets.resolve_uri_path(uri);
    if !path.is_file() {
        return None;
    }
    let ts = (frame_idx as f64) / (fps.max(0.1) as f64);
    let out = match std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-ss",
            &format!("{ts:.4}"),
            "-i",
            &path.to_string_lossy(),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ])
        .output()
    {
        Ok(o) if o.status.success() && !o.stdout.is_empty() => o.stdout,
        Ok(_) => return None,
        Err(e) => {
            if cache.ffmpeg_unavailable_logged.insert(uri.to_string()) {
                log::warn!("VideoSourceComp ffmpeg unavailable for '{uri}': {e}");
            }
            return None;
        }
    };
    let img = image::load_from_memory(&out).ok()?;
    let rgba = img.to_rgba8();
    let entry = (rgba.width(), rgba.height(), rgba.into_raw());
    if cache.ffmpeg_frame_cache.len() > 128 {
        cache.ffmpeg_frame_cache.clear();
    }
    cache.ffmpeg_frame_cache.insert(key, entry.clone());
    Some(entry)
}

#[cfg(target_arch = "wasm32")]
fn extract_ffmpeg_frame(
    _assets: &AssetServer,
    _uri: &str,
    _fps: f32,
    _frame_idx: u32,
    _cache: &mut VideoPlaybackCache,
) -> Option<(u32, u32, Vec<u8>)> {
    None
}

fn resolve_surface_tex_slot(
    raw: Option<&str>,
    assets: &AssetServer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    cache: &mut VideoPlaybackCache,
) -> Option<String> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Some(dyn_name) = raw.strip_prefix("dyn://") {
        let trimmed = dyn_name.trim();
        return if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    if let Some(slot) = cache.static_uri_slots.get(raw) {
        if renderer.dynamic_textures().contains(slot) {
            return Some(slot.clone());
        }
    }
    if raw.starts_with("res://") || raw.contains('.') || raw.contains('/') || raw.contains('\\') {
        if let Ok(bytes) = assets.read_raw_uri_bytes(raw) {
            let slot = static_slot_key(raw);
            if renderer
                .dynamic_textures_mut()
                .load_image_bytes(device, queue, &slot, &bytes, true)
                .is_ok()
            {
                cache.static_uri_slots.insert(raw.to_string(), slot.clone());
                return Some(slot);
            }
        }
    }
    Some(normalize_slot_name(raw).to_string())
}

#[allow(clippy::too_many_arguments)]
pub fn sync_textured_surfaces_and_videos(
    world: &mut GameWorld,
    assets: &AssetServer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    cache: &mut VideoPlaybackCache,
    dt: f32,
    advance_time: bool,
) {
    // 1. Advance and pump VideoSourceComp slots into DynamicTexturePool.
    let ids = world.entity_ids().to_vec();
    for id in ids {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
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
            VideoSourceKind::FfmpegFile { uri, fps, .. } => {
                if uri.trim().is_empty() {
                    continue;
                }
                let frame_idx = (playback_time * fps.max(0.1)).floor() as u32;
                let key = (id.0, slot.clone());
                if cache.last_uploaded_frame.get(&key) == Some(&frame_idx)
                    && renderer.dynamic_textures().contains(&slot)
                {
                    continue;
                }
                if let Some((w, h, pixels)) =
                    extract_ffmpeg_frame(assets, &uri, fps, frame_idx, cache)
                {
                    if renderer
                        .dynamic_textures_mut()
                        .upload_rgba8(device, queue, &slot, w, h, true, &pixels)
                        .is_ok()
                    {
                        cache.last_uploaded_frame.insert(key, frame_idx);
                    }
                }
            }
            VideoSourceKind::WebVideoElement { .. } => {
                // Pumped directly from browser DOM `<video>` via `queue.copy_external_image_to_texture` in `splax-player-web`.
            }
        }
    }

    // 2. Collect active TexturedSurfaceComp entities.
    let mut items = Vec::new();
    let mut next_prev_models = HashMap::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(ts) = world.ecs.get::<&TexturedSurfaceComp>(e) else {
            continue;
        };
        if !ts.enabled {
            continue;
        }
        let model = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let prev_model = cache.prev_models.get(&id.0).copied().unwrap_or(model);
        next_prev_models.insert(id.0, model);

        let albedo_slot = resolve_surface_tex_slot(
            ts.albedo_tex.as_deref(),
            assets,
            device,
            queue,
            renderer,
            cache,
        );
        let emissive_slot = resolve_surface_tex_slot(
            ts.emissive_tex.as_deref(),
            assets,
            device,
            queue,
            renderer,
            cache,
        );
        let base_color_linear = [
            srgb_u8_to_linear(ts.base_color[0]),
            srgb_u8_to_linear(ts.base_color[1]),
            srgb_u8_to_linear(ts.base_color[2]),
        ];
        items.push(SceneTexturedSurfaceItem {
            entity_id: (id.0 as u32).max(1),
            model,
            prev_model,
            mesh: ts.mesh.clone(),
            albedo_slot,
            emissive_slot,
            base_color_linear,
            emissive_linear: ts.emissive_color,
            emissive_intensity: ts.emissive_intensity,
            roughness: ts.roughness,
            metallic: ts.metallic,
            double_sided: ts.double_sided,
            outline_group_id: ts.outline_group_id,
        });
    }
    cache.prev_models = next_prev_models;
    renderer.set_scene_textured_surfaces(items);

    // 3. Collect offscreen-RTT UiCanvasComp batches.
    let rtt_batches = build_world_ui_rtt_batches(world);
    renderer.set_ui_rtt_batches(rtt_batches);
}
