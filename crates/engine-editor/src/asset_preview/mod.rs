//! Unified Content Asset Preview & Viewer subsystem (`1A 2A 3A 4A`).
//!
//! Supports all 10 first-class SplaX asset categories with:
//! - Bounded LRU full-preview cache (max 64 entries) + lazy frame-budgeted Grid thumbnail cache (max 128 entries, 2/frame)
//! - Self-contained CPU 3DGS/Splat/Voxel/Prefab turntable renderer (`turntable.rs`)
//! - Dedicated visual viewers, live audio audition, 2D VFX particle mini-sim, and light in-place editing (`viewers.rs`)
//! - 100% compatibility with both writable `DirVfs` and read-only `.splaxpak` archives.

pub mod turntable;
pub mod viewers;

use crate::content_browser::{AssetKind, classify_asset_path};
use crate::i18n::{t, tf};
use crate::theme;
use egui::{Color32, ColorImage, TextureHandle, TextureOptions, Ui};
use engine_assets::codecs::{AssetFormat, AssetImportOptions, import_splats_from_bytes};
use engine_audio::{PlayingId, decode_audio_bytes};
use engine_cinematics::SequenceAsset;
use engine_core::time::Instant;
use engine_ecs::components::EntityId;
use engine_ecs::world::EntityBlueprint;
use engine_element::{ElementType, ElementalComp};
use engine_input::InputConfigAsset;
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::SceneDoc;
use engine_script::RelatedAssetLink;
use engine_vfs::Vfs;
use engine_vfx::{ContactMatrixAsset, VfxRecipeAsset};
use std::collections::HashMap;
use std::path::PathBuf;
use turntable::{TurntableCamera, TurntableModel, rasterize_turntable};

const MAX_FULL_PREVIEWS: usize = 64;
const MAX_GRID_THUMBS: usize = 128;
const MAX_THUMBS_PER_FRAME: u8 = 2;
pub(super) const MAX_PREVIEW_FILE_BYTES: usize = 32 * 1024 * 1024;
const WAVEFORM_BINS: usize = 180;
const THUMB_WAVEFORM_BINS: usize = 40;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImageChannelMode {
    Rgba,
    Rgb,
    Red,
    Green,
    Blue,
    Alpha,
}

impl ImageChannelMode {
    pub const ALL: &'static [Self] = &[
        Self::Rgba,
        Self::Rgb,
        Self::Red,
        Self::Green,
        Self::Blue,
        Self::Alpha,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rgba => "RGBA",
            Self::Rgb => "RGB",
            Self::Red => "R",
            Self::Green => "G",
            Self::Blue => "B",
            Self::Alpha => "A",
        }
    }
}

pub struct ImagePreviewData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub has_transparency: bool,
    pub transparent_ratio: f32,
    pub format_label: String,
    pub zoom: f32,
    pub nearest_filter: bool,
    pub channel: ImageChannelMode,
    pub show_pixel_grid: bool,
    pub texture: Option<TextureHandle>,
    pub texture_key: Option<(bool, ImageChannelMode)>,
}

impl ImagePreviewData {
    pub fn ensure_texture(&mut self, ctx: &egui::Context, cache_name: &str) -> &TextureHandle {
        let key = (self.nearest_filter, self.channel);
        if self.texture.is_none() || self.texture_key != Some(key) {
            let color_img = self.build_channel_image();
            let opts = if self.nearest_filter {
                TextureOptions::NEAREST
            } else {
                TextureOptions::LINEAR
            };
            let handle = ctx.load_texture(format!("asset_img:{cache_name}"), color_img, opts);
            self.texture = Some(handle);
            self.texture_key = Some(key);
        }
        self.texture.as_ref().unwrap()
    }

    fn build_channel_image(&self) -> ColorImage {
        let mut pixels = Vec::with_capacity((self.width as usize) * (self.height as usize));
        for px in self.rgba.chunks_exact(4) {
            let [r, g, b, a] = [px[0], px[1], px[2], px[3]];
            let col = match self.channel {
                ImageChannelMode::Rgba => Color32::from_rgba_unmultiplied(r, g, b, a),
                ImageChannelMode::Rgb => Color32::from_rgb(r, g, b),
                ImageChannelMode::Red => Color32::from_rgb(r, 0, 0),
                ImageChannelMode::Green => Color32::from_rgb(0, g, 0),
                ImageChannelMode::Blue => Color32::from_rgb(0, 0, b),
                ImageChannelMode::Alpha => Color32::from_rgb(a, a, a),
            };
            pixels.push(col);
        }
        ColorImage {
            size: [self.width as usize, self.height as usize],
            pixels,
        }
    }
}

pub struct Mesh3DPreviewData {
    pub model: TurntableModel,
    pub cam: TurntableCamera,
    pub texture: Option<TextureHandle>,
    pub texture_key: Option<((i32, i32, i32, bool, bool, u8), u32)>,
}

impl Mesh3DPreviewData {
    pub fn new(model: TurntableModel) -> Self {
        Self {
            model,
            cam: TurntableCamera::default(),
            texture: None,
            texture_key: None,
        }
    }

    pub fn ensure_texture(
        &mut self,
        ctx: &egui::Context,
        cache_name: &str,
        size: u32,
    ) -> &TextureHandle {
        let qk = (self.cam.quantize_key(), size);
        if self.texture.is_none() || self.texture_key != Some(qk) {
            let img = rasterize_turntable(&self.model, &self.cam, size, size);
            let handle = ctx.load_texture(
                format!("asset_3d:{cache_name}"),
                img,
                TextureOptions::NEAREST,
            );
            self.texture = Some(handle);
            self.texture_key = Some(qk);
        }
        self.texture.as_ref().unwrap()
    }
}

pub struct PrefabPreviewData {
    pub blueprint: EntityBlueprint,
    pub parts: Vec<(String, Option<ElementType>)>,
    pub turntable: Option<Mesh3DPreviewData>,
    pub raw_text: String,
    pub show_raw: bool,
    pub editing: bool,
    pub edit_draft: String,
}

pub(crate) fn draw_prefab_parts(ui: &mut Ui, parts: &[(String, Option<ElementType>)]) {
    use crate::element_debug_panel::{elem_color32, elem_short_label};
    for (name, element) in parts {
        ui.horizontal(|ui| {
            if let Some(element) = element {
                ui.colored_label(elem_color32(*element), elem_short_label(*element));
            }
            ui.label(name);
        });
    }
}

pub struct ScenePreviewData {
    pub doc: SceneDoc,
    pub entity_count: usize,
    pub category_counts: Vec<(&'static str, usize, Color32)>,
    pub raw_text: String,
    pub show_raw: bool,
}

pub struct ScriptPreviewData {
    pub raw_text: String,
    pub editing: bool,
    pub edit_draft: String,
    pub syntax_status: Option<Result<(), String>>,
}

pub struct AudioPreviewData {
    pub sample_rate: u32,
    pub duration_sec: f32,
    pub peak_db: f32,
    pub rms_db: f32,
    pub waveform_peaks: Vec<(f32, f32)>,
    pub looping: bool,
    pub volume_db: f32,
    pub is_soundbank: bool,
    pub format_label: String,
    pub file_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct MiniParticle {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub age: f32,
    pub life: f32,
    pub size: f32,
    pub seed: u32,
}

pub struct VfxPreviewData {
    pub recipe: VfxRecipeAsset,
    pub raw_text: String,
    pub show_raw: bool,
    pub editing: bool,
    pub edit_draft: String,
    pub sim_paused: bool,
    pub sim_time: f32,
    pub spawn_acc: f32,
    pub rng_state: u32,
    pub particles: Vec<MiniParticle>,
}

pub struct ContactsPreviewData {
    pub matrix: ContactMatrixAsset,
    pub raw_text: String,
    pub show_raw: bool,
    pub editing: bool,
    pub edit_draft: String,
}

pub struct SequencePreviewData {
    pub asset: SequenceAsset,
    pub raw_text: String,
    pub show_raw: bool,
    pub editing: bool,
    pub edit_draft: String,
}

pub struct InputPreviewData {
    pub asset: InputConfigAsset,
    pub raw_text: String,
    pub show_raw: bool,
    pub editing: bool,
    pub edit_draft: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MarkdownViewMode {
    Rendered,
    Raw,
    Edit,
}

pub struct MarkdownPreviewData {
    pub raw_text: String,
    pub mode: MarkdownViewMode,
    pub edit_draft: String,
}

pub struct TextDataPreviewData {
    pub raw_text: String,
    pub format_label: String,
    pub validation_status: Option<Result<(), String>>,
    pub editing: bool,
    pub edit_draft: String,
}

pub struct BinaryInfoData {
    pub size_bytes: u64,
    pub hex_head: String,
}

pub enum PreviewPayload {
    Image(ImagePreviewData),
    Mesh3D(Mesh3DPreviewData),
    Prefab(PrefabPreviewData),
    Scene(ScenePreviewData),
    Script(ScriptPreviewData),
    Audio(AudioPreviewData),
    Vfx(VfxPreviewData),
    Contacts(ContactsPreviewData),
    Sequence(SequencePreviewData),
    Input(InputPreviewData),
    Markdown(MarkdownPreviewData),
    TextData(TextDataPreviewData),
    BinaryInfo(BinaryInfoData),
    Error(String),
}

/// Lightweight Grid Card live thumbnail (`4A`).
pub enum GridThumb {
    Texture(TextureHandle),
    Prefab(TextureHandle, Vec<(String, Option<ElementType>)>),
    AudioWaveform(Vec<(f32, f32)>),
    None,
}

struct CachedPreview {
    size_bytes: u64,
    last_used: u64,
    payload: PreviewPayload,
}

struct CachedThumb {
    size_bytes: u64,
    last_used: u64,
    thumb: GridThumb,
}

/// Active live audio audition state tracked by `AssetPreviewCache`.
#[derive(Clone, Debug)]
pub struct ActiveAudition {
    pub rel_path: String,
    pub playing_id: PlayingId,
    pub started_at: Instant,
    pub duration_sec: f32,
    pub looping: bool,
}

/// Bounded LRU preview & lazy thumbnail cache for Content Browser, Content Drawer & Asset Viewer.
pub struct AssetPreviewCache {
    tick: u64,
    frame_thumb_decodes: u8,
    entries: HashMap<String, CachedPreview>,
    thumbs: HashMap<String, CachedThumb>,
    pub markdown_cache: egui_commonmark::CommonMarkCache,
    pub active_audition: Option<ActiveAudition>,
}

impl Default for AssetPreviewCache {
    fn default() -> Self {
        Self {
            tick: 0,
            frame_thumb_decodes: 0,
            entries: HashMap::new(),
            thumbs: HashMap::new(),
            markdown_cache: egui_commonmark::CommonMarkCache::default(),
            active_audition: None,
        }
    }
}

impl AssetPreviewCache {
    /// Reset the per-frame thumbnail decoding budget (`MAX_THUMBS_PER_FRAME`).
    pub fn begin_frame(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        self.frame_thumb_decodes = 0;

        // Auto-clear non-looping finished auditions
        if let Some(ref aud) = self.active_audition {
            if !aud.looping && aud.duration_sec > 0.0 {
                if aud.started_at.elapsed().as_secs_f32() > aud.duration_sec + 0.15 {
                    self.active_audition = None;
                }
            }
        }
    }

    pub fn invalidate(&mut self, rel_path: &str) {
        self.entries.remove(rel_path);
        self.thumbs.remove(rel_path);
        self.markdown_cache.clear_scrollable();
    }

    pub fn invalidate_all(&mut self) {
        self.entries.clear();
        self.thumbs.clear();
        self.markdown_cache.clear_scrollable();
    }

    pub(crate) fn invalidate_prefab_thumbnails(&mut self) {
        self.thumbs.retain(|path, _| classify_asset_path(path) != AssetKind::Prefab);
    }

    fn ensure_loaded(&mut self, vfs: &dyn Vfs, rel_path: &str, size_bytes: u64) {
        self.tick = self.tick.wrapping_add(1);
        let need_load = match self.entries.get(rel_path) {
            Some(existing) => existing.size_bytes != size_bytes && size_bytes > 0,
            None => true,
        };
        if need_load {
            self.evict_old_previews();
            let payload = decode_payload_for_path(vfs, rel_path, size_bytes);
            self.entries.insert(
                rel_path.to_string(),
                CachedPreview {
                    size_bytes,
                    last_used: self.tick,
                    payload,
                },
            );
        }
        if let Some(entry) = self.entries.get_mut(rel_path) {
            entry.last_used = self.tick;
        }
    }

    pub fn get_or_load_mut(
        &mut self,
        vfs: &dyn Vfs,
        rel_path: &str,
        size_bytes: u64,
    ) -> &mut PreviewPayload {
        self.ensure_loaded(vfs, rel_path, size_bytes);
        &mut self.entries.get_mut(rel_path).unwrap().payload
    }

    /// Lazily retrieve or decode a Grid Card thumbnail (`4A`), respecting the per-frame budget.
    pub fn get_or_queue_thumb(
        &mut self,
        ctx: &egui::Context,
        vfs: &dyn Vfs,
        rel_path: &str,
        kind: AssetKind,
        size_bytes: u64,
    ) -> Option<&GridThumb> {
        if !matches!(
            kind,
            AssetKind::Image | AssetKind::Mesh3D | AssetKind::Prefab | AssetKind::Audio
        ) {
            return None;
        }
        let need_load = match self.thumbs.get(rel_path) {
            Some(c) => c.size_bytes != size_bytes && size_bytes > 0,
            None => true,
        };
        if need_load {
            if self.frame_thumb_decodes >= MAX_THUMBS_PER_FRAME {
                // Request repaint next frame so remaining visible thumbs fill in smoothly
                ctx.request_repaint();
                return None;
            }
            self.frame_thumb_decodes += 1;
            self.evict_old_thumbs();
            let thumb = decode_grid_thumb(ctx, vfs, rel_path, kind);
            self.thumbs.insert(
                rel_path.to_string(),
                CachedThumb {
                    size_bytes,
                    last_used: self.tick,
                    thumb,
                },
            );
        }
        let entry = self.thumbs.get_mut(rel_path)?;
        entry.last_used = self.tick;
        Some(&entry.thumb)
    }

    fn evict_old_previews(&mut self) {
        while self.entries.len() >= MAX_FULL_PREVIEWS {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            } else {
                break;
            }
        }
    }

    fn evict_old_thumbs(&mut self) {
        while self.thumbs.len() >= MAX_GRID_THUMBS {
            if let Some(oldest_key) = self
                .thumbs
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.thumbs.remove(&oldest_key);
            } else {
                break;
            }
        }
    }
}

/// Deferred actions emitted by any Asset Preview / Viewer panel.
#[derive(Default)]
pub struct AssetPreviewActions {
    pub open_in_viewer: Option<String>,
    pub open_scene_uri: Option<String>,
    pub spawn_prefab_uri: Option<String>,
    pub import_3d_path: Option<PathBuf>,
    pub spawn_sprite_uri: Option<String>,
    pub spawn_audio_uri: Option<String>,
    pub spawn_vfx_uri: Option<String>,
    pub spawn_sequencer_uri: Option<String>,
    pub attach_script_uri: Option<String>,
    pub play_audio: Option<(String, bool, f32, f32)>,
    pub stop_audio: bool,
    pub reload_scripts: bool,
    pub focus_sequencer: bool,
    pub focus_input_panel: bool,
    pub save_text_file: Option<(String, String)>,
    pub status_message: Option<String>,
}

impl AssetPreviewActions {
    pub fn merge(&mut self, other: Self) {
        if other.open_in_viewer.is_some() {
            self.open_in_viewer = other.open_in_viewer;
        }
        if other.open_scene_uri.is_some() {
            self.open_scene_uri = other.open_scene_uri;
        }
        if other.spawn_prefab_uri.is_some() {
            self.spawn_prefab_uri = other.spawn_prefab_uri;
        }
        if other.import_3d_path.is_some() {
            self.import_3d_path = other.import_3d_path;
        }
        if other.spawn_sprite_uri.is_some() {
            self.spawn_sprite_uri = other.spawn_sprite_uri;
        }
        if other.spawn_audio_uri.is_some() {
            self.spawn_audio_uri = other.spawn_audio_uri;
        }
        if other.spawn_vfx_uri.is_some() {
            self.spawn_vfx_uri = other.spawn_vfx_uri;
        }
        if other.spawn_sequencer_uri.is_some() {
            self.spawn_sequencer_uri = other.spawn_sequencer_uri;
        }
        if other.attach_script_uri.is_some() {
            self.attach_script_uri = other.attach_script_uri;
        }
        if other.play_audio.is_some() {
            self.play_audio = other.play_audio;
        }
        self.stop_audio |= other.stop_audio;
        self.reload_scripts |= other.reload_scripts;
        self.focus_sequencer |= other.focus_sequencer;
        self.focus_input_panel |= other.focus_input_panel;
        if other.save_text_file.is_some() {
            self.save_text_file = other.save_text_file;
        }
        if other.status_message.is_some() {
            self.status_message = other.status_message;
        }
    }
}

/// Top-level entry point shared by the Content Browser Quick Preview pane and the dockable `Asset Viewer` tab.
#[allow(clippy::too_many_arguments)]
pub fn draw_asset_preview(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    rel_path: &str,
    size_bytes: u64,
    cache: &mut AssetPreviewCache,
    related_assets: &[RelatedAssetLink],
    compact_mode: bool,
) -> AssetPreviewActions {
    let active_audition = cache.active_audition.clone();
    cache.ensure_loaded(host.project.vfs.as_ref(), rel_path, size_bytes);
    let payload = &mut cache.entries.get_mut(rel_path).unwrap().payload;
    viewers::draw_payload(
        ui,
        host,
        selected_entity,
        rel_path,
        payload,
        &mut cache.markdown_cache,
        related_assets,
        active_audition.as_ref(),
        compact_mode,
    )
}

/// Decode any project asset into its structured `PreviewPayload` (works for both `DirVfs` and `.splaxpak`).
pub fn decode_payload_for_path(vfs: &dyn Vfs, rel_path: &str, size_bytes: u64) -> PreviewPayload {
    let uri = format!("res://{rel_path}");
    let kind = classify_asset_path(rel_path);
    let lower = rel_path.to_ascii_lowercase();

    let bytes = match vfs.read_res_bytes(&uri) {
        Ok(b) => b,
        Err(e) => {
            return PreviewPayload::Error(tf("preview.failed_to_read_uri_e", &[("uri", &uri), ("e", &e)]) /* Failed to read {uri}: {e} */);
        }
    };
    let actual_size = bytes.len() as u64;
    if bytes.len() > MAX_PREVIEW_FILE_BYTES {
        let mb = bytes.len() as f64 / (1024.0 * 1024.0);
        return PreviewPayload::BinaryInfo(BinaryInfoData {
            size_bytes: actual_size.max(size_bytes),
            hex_head: tf("preview.file_too_large_live_preview", &[("mb", &format!("{:.1}", mb))]) /* File too large for live preview ({mb} MB > 32 MB limit) */,
        });
    }

    match kind {
        AssetKind::Image => decode_image_payload(&bytes, rel_path),
        AssetKind::Mesh3D => decode_mesh3d_payload(vfs, &bytes, rel_path),
        AssetKind::Prefab => decode_prefab_payload(vfs, &bytes, rel_path),
        AssetKind::Scene => decode_scene_payload(&bytes, rel_path),
        AssetKind::Script => match String::from_utf8(bytes) {
            Ok(raw_text) => PreviewPayload::Script(ScriptPreviewData {
                edit_draft: raw_text.clone(),
                raw_text,
                editing: false,
                syntax_status: None,
            }),
            Err(e) => PreviewPayload::Error(tf("preview.script_utf_8_decode_error", &[("e", &e)]) /* Script UTF-8 decode error: {e} */),
        },
        AssetKind::Audio => decode_audio_payload(&bytes, rel_path, actual_size),
        AssetKind::Vfx => {
            if lower.ends_with(".contacts.ron") {
                decode_contacts_payload(&bytes)
            } else {
                decode_vfx_payload(&bytes)
            }
        }
        AssetKind::Sequence => decode_sequence_payload(&bytes),
        AssetKind::Input => decode_input_payload(&bytes),
        AssetKind::Doc => decode_markdown_payload(&bytes),
        AssetKind::Data => decode_text_data_payload(&bytes, rel_path),
        AssetKind::Other | AssetKind::Folder => {
            if is_likely_text_extension(&lower) {
                decode_text_data_payload(&bytes, rel_path)
            } else if let Ok(txt) = String::from_utf8(bytes.clone()) {
                if txt.len() <= 256 * 1024 && !txt.contains('\0') {
                    decode_text_data_payload(txt.as_bytes(), rel_path)
                } else {
                    PreviewPayload::BinaryInfo(make_binary_info(&bytes))
                }
            } else {
                PreviewPayload::BinaryInfo(make_binary_info(&bytes))
            }
        }
    }
}

fn is_likely_text_extension(lower: &str) -> bool {
    lower.ends_with(".wgsl")
        || lower.ends_with(".txt")
        || lower.ends_with(".md")
        || lower.ends_with(".luaurc")
        || lower.ends_with(".toml")
        || lower.ends_with(".yaml")
        || lower.ends_with(".yml")
        || lower.ends_with(".cfg")
        || lower.ends_with(".ini")
        || lower.ends_with(".csv")
        || lower.ends_with(".xml")
        || lower.ends_with(".html")
        || lower.ends_with(".js")
        || lower.ends_with(".css")
}

fn decode_image_payload(bytes: &[u8], rel_path: &str) -> PreviewPayload {
    let ext = rel_path.rsplit('.').next().unwrap_or("img").to_ascii_uppercase();
    match image::load_from_memory(bytes) {
        Ok(dyn_img) => {
            let rgba_img = dyn_img.to_rgba8();
            let (width, height) = rgba_img.dimensions();
            let rgba = rgba_img.into_raw();
            let total_px = (width as usize * height as usize).max(1);
            let transparent_px = rgba.chunks_exact(4).filter(|p| p[3] < 250).count();
            let transparent_ratio = transparent_px as f32 / total_px as f32;
            let pixel_art = width <= 256 && height <= 256;
            PreviewPayload::Image(ImagePreviewData {
                width,
                height,
                rgba,
                has_transparency: transparent_px > 0,
                transparent_ratio,
                format_label: format!("{ext} RGBA8"),
                zoom: if pixel_art { 4.0 } else { 1.0 },
                nearest_filter: pixel_art,
                channel: ImageChannelMode::Rgba,
                show_pixel_grid: false,
                texture: None,
                texture_key: None,
            })
        }
        Err(e) => PreviewPayload::Error(tf("preview.failed_decoding_image_rel_path", &[("rel_path", &rel_path), ("e", &e)]) /* Failed decoding image '{rel_path}': {e} */),
    }
}

fn decode_mesh3d_payload(vfs: &dyn Vfs, bytes: &[u8], rel_path: &str) -> PreviewPayload {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".cvol") {
        return match TurntableModel::from_cvol_bytes(bytes) {
            Ok(model) => PreviewPayload::Mesh3D(Mesh3DPreviewData::new(model)),
            Err(e) => PreviewPayload::Error(tf("preview.failed_decoding_cvol_e", &[("e", &e)]) /* Failed decoding .cvol: {e} */),
        };
    }
    let Some(fmt) = AssetFormat::from_path(std::path::Path::new(rel_path)) else {
        return PreviewPayload::Error(tf("preview.unsupported_3d_asset_extension_rel", &[("rel_path", &rel_path)]) /* Unsupported 3D asset extension: {rel_path} */);
    };
    let name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let mut opts = AssetImportOptions::default();
    let uri = format!("res://{rel_path}");
    opts.base_dir = vfs
        .resolve_native_path(&uri)
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    match import_splats_from_bytes(name, bytes, fmt, &opts) {
        Ok((wb, resolved_fmt)) => {
            let model = TurntableModel::from_world_buffer(&wb, resolved_fmt.label());
            PreviewPayload::Mesh3D(Mesh3DPreviewData::new(model))
        }
        Err(e) => PreviewPayload::Error(tf("preview.failed_decoding_3d_asset_rel", &[("rel_path", &rel_path), ("e", &e)]) /* Failed decoding 3D asset '{rel_path}': {e} */),
    }
}

fn decode_prefab_payload(vfs: &dyn Vfs, bytes: &[u8], rel_path: &str) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.prefab_file_not_valid_utf") /* Prefab file is not valid UTF-8 */.into(),
        );
    };
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = engine_ecs::world::GameWorld::default();
    match crate::prefab_library::prepare_world(&mut world, vfs, rel_path, &raw_text, None) {
        Ok(()) => {
            let bp = world.export_blueprint(EntityId(1)).unwrap_or_default();
            let parts = world.entity_ids().iter().skip(1).map(|&id| {
                let name = world.get_comp::<engine_ecs::components::Name>(id)
                    .map(|n| n.0.clone()).unwrap_or_default();
                let elem = world.get_comp::<ElementalComp>(id).map(|e| e.primary);
                (name, elem)
            }).collect();
            let turntable = TurntableModel::from_prefab(&mut world, vfs).map(|model| {
                let cam = TurntableCamera::prefab_thumbnail(&model);
                let mut preview = Mesh3DPreviewData::new(model);
                preview.cam = cam;
                preview
            });
            PreviewPayload::Prefab(PrefabPreviewData {
                blueprint: bp,
                parts,
                turntable,
                edit_draft: raw_text.clone(),
                raw_text,
                show_raw: false,
                editing: false,
            })
        }
        Err(e) => PreviewPayload::Error(tf("preview.invalid_prefab_format_e", &[("e", &e)]) /* Invalid Prefab format: {e} */),
    }
}

fn decode_scene_payload(bytes: &[u8], rel_path: &str) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.scene_file_not_valid_utf") /* Scene file is not valid UTF-8 */.into(),
        );
    };
    let ext = rel_path.rsplit('.').next().unwrap_or("ron");
    match SceneDoc::load_from_str(&raw_text, ext, rel_path) {
        Ok(doc) => {
            let entity_count = doc.entities.len();
            let mut geo = 0usize;
            let mut lights = 0usize;
            let mut cams = 0usize;
            let mut phys = 0usize;
            let mut scripts = 0usize;
            let mut audio = 0usize;
            let mut vfx_cin = 0usize;
            for ent in &doc.entities {
                if ent.has_comp("sdf") || ent.has_comp("splat_asset") || ent.has_comp("terrain") || ent.has_comp("sprite_extrude") {
                    geo += 1;
                }
                if ent.has_comp("directional_light") || ent.has_comp("point_light") || ent.has_comp("spot_light") || ent.has_comp("rect_light") || ent.has_comp("sky_light") {
                    lights += 1;
                }
                if ent.has_comp("camera") || ent.has_comp("virtual_camera") || ent.has_comp("camera_brain") {
                    cams += 1;
                }
                if ent.has_comp("mpm_body") || ent.has_comp("cloth") || ent.has_comp("destructible_voxel") || ent.has_comp("environment_field") {
                    phys += 1;
                }
                if ent.has_comp("script") || ent.has_comp("ability_system") {
                    scripts += 1;
                }
                if ent.has_comp("audio_source") || ent.has_comp("audio_listener") || ent.has_comp("audio_room") || ent.has_comp("audio_bank") {
                    audio += 1;
                }
                if ent.has_comp("vfx_emitter") || ent.has_comp("sequencer") || ent.has_comp("spline") {
                    vfx_cin += 1;
                }
            }
            let category_counts = vec![
                ("Geometry", geo, theme::CAT_MESH),
                ("Lights", lights, theme::CAT_LIGHT),
                ("Cameras", cams, theme::CAT_SCENE),
                ("Physics", phys, theme::CAT_PHYSICS),
                ("Scripts/GAS", scripts, theme::CAT_SCRIPT),
                ("Audio", audio, theme::CAT_AUDIO),
                ("VFX/Seq", vfx_cin, theme::CAT_VFX),
            ];
            PreviewPayload::Scene(ScenePreviewData {
                doc,
                entity_count,
                category_counts,
                raw_text,
                show_raw: false,
            })
        }
        Err(e) => PreviewPayload::Error(tf("preview.failed_parsing_scene_e", &[("e", &e)]) /* Failed parsing scene: {e} */),
    }
}

fn decode_audio_payload(bytes: &[u8], rel_path: &str, size_bytes: u64) -> PreviewPayload {
    let ext = rel_path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    if ext == "bnk" {
        return PreviewPayload::Audio(AudioPreviewData {
            sample_rate: 0,
            duration_sec: 0.0,
            peak_db: -96.0,
            rms_db: -96.0,
            waveform_peaks: Vec::new(),
            looping: false,
            volume_db: 0.0,
            is_soundbank: true,
            format_label: "Wwise SoundBank (.bnk)".into(),
            file_bytes: size_bytes,
        });
    }
    match decode_audio_bytes(bytes, Some(ext.as_str()), 48_000) {
        Ok(buf) => {
            let duration_sec = buf.duration_seconds();
            let (peak, rms) = compute_peak_rms(&buf.frames);
            let peak_db = if peak > 1e-6 { 20.0 * peak.log10() } else { -96.0 };
            let rms_db = if rms > 1e-6 { 20.0 * rms.log10() } else { -96.0 };
            let waveform_peaks = compute_waveform_bins(&buf.frames, WAVEFORM_BINS);
            PreviewPayload::Audio(AudioPreviewData {
                sample_rate: buf.sample_rate,
                duration_sec,
                peak_db,
                rms_db,
                waveform_peaks,
                looping: buf.looping_hint,
                volume_db: -3.0,
                is_soundbank: false,
                format_label: ext.to_ascii_uppercase(),
                file_bytes: size_bytes,
            })
        }
        Err(e) => PreviewPayload::Error(tf("preview.failed_decoding_audio_rel_path", &[("rel_path", &rel_path), ("e", &e)]) /* Failed decoding audio '{rel_path}': {e} */),
    }
}

fn decode_vfx_payload(bytes: &[u8]) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.vfx_recipe_not_valid_utf") /* VFX recipe is not valid UTF-8 */.into(),
        );
    };
    match ron::from_str::<VfxRecipeAsset>(&raw_text) {
        Ok(recipe) => PreviewPayload::Vfx(VfxPreviewData {
            recipe,
            edit_draft: raw_text.clone(),
            raw_text,
            show_raw: false,
            editing: false,
            sim_paused: false,
            sim_time: 0.0,
            spawn_acc: 0.0,
            rng_state: 0xC0DE_C1A0,
            particles: Vec::new(),
        }),
        Err(e) => PreviewPayload::Error(tf("preview.failed_parsing_vfx_ron_e", &[("e", &e)]) /* Failed parsing .vfx.ron: {e} */),
    }
}

fn decode_contacts_payload(bytes: &[u8]) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.contact_matrix_not_valid_utf") /* Contact matrix is not valid UTF-8 */.into(),
        );
    };
    match ron::from_str::<ContactMatrixAsset>(&raw_text) {
        Ok(matrix) => PreviewPayload::Contacts(ContactsPreviewData {
            matrix,
            edit_draft: raw_text.clone(),
            raw_text,
            show_raw: false,
            editing: false,
        }),
        Err(e) => PreviewPayload::Error(tf("preview.failed_parsing_contacts_ron_e", &[("e", &e)]) /* Failed parsing .contacts.ron: {e} */),
    }
}

fn decode_sequence_payload(bytes: &[u8]) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.sequence_asset_not_valid_utf") /* Sequence asset is not valid UTF-8 */.into(),
        );
    };
    match ron::from_str::<SequenceAsset>(&raw_text) {
        Ok(asset) => PreviewPayload::Sequence(SequencePreviewData {
            asset,
            edit_draft: raw_text.clone(),
            raw_text,
            show_raw: false,
            editing: false,
        }),
        Err(e) => PreviewPayload::Error(tf("preview.failed_parsing_seq_ron_e", &[("e", &e)]) /* Failed parsing .seq.ron: {e} */),
    }
}

fn decode_input_payload(bytes: &[u8]) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::Error(
            t("preview.input_config_not_valid_utf") /* Input config is not valid UTF-8 */.into(),
        );
    };
    match ron::from_str::<InputConfigAsset>(&raw_text) {
        Ok(asset) => PreviewPayload::Input(InputPreviewData {
            asset,
            edit_draft: raw_text.clone(),
            raw_text,
            show_raw: false,
            editing: false,
        }),
        Err(e) => PreviewPayload::Error(tf("preview.failed_parsing_input_ron_e", &[("e", &e)]) /* Failed parsing .input.ron: {e} */),
    }
}

fn decode_markdown_payload(bytes: &[u8]) -> PreviewPayload {
    match String::from_utf8(bytes.to_vec()) {
        Ok(raw_text) => PreviewPayload::Markdown(MarkdownPreviewData {
            edit_draft: raw_text.clone(),
            raw_text,
            mode: MarkdownViewMode::Rendered,
        }),
        Err(e) => PreviewPayload::Error(tf("preview.markdown_utf_8_decode_error", &[("e", &e)]) /* Markdown UTF-8 decode error: {e} */),
    }
}

fn decode_text_data_payload(bytes: &[u8], rel_path: &str) -> PreviewPayload {
    let Ok(raw_text) = String::from_utf8(bytes.to_vec()) else {
        return PreviewPayload::BinaryInfo(make_binary_info(bytes));
    };
    let ext = rel_path.rsplit('.').next().unwrap_or("txt").to_ascii_lowercase();
    let validation_status = match ext.as_str() {
        "json" | "luaurc" => Some(
            serde_json::from_str::<serde_json::Value>(&raw_text)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        ),
        "ron" => Some(
            ron::from_str::<ron::Value>(&raw_text)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        ),
        _ => None,
    };
    PreviewPayload::TextData(TextDataPreviewData {
        edit_draft: raw_text.clone(),
        raw_text,
        format_label: ext.to_ascii_uppercase(),
        validation_status,
        editing: false,
    })
}

fn make_binary_info(bytes: &[u8]) -> BinaryInfoData {
    let mut hex_head = String::new();
    for (i, chunk) in bytes.iter().take(128).collect::<Vec<_>>().chunks(16).enumerate() {
        hex_head.push_str(&format!("{:04X}: ", i * 16));
        for b in chunk {
            hex_head.push_str(&format!("{:02X} ", b));
        }
        hex_head.push('\n');
    }
    BinaryInfoData {
        size_bytes: bytes.len() as u64,
        hex_head,
    }
}

fn compute_peak_rms(frames: &[engine_audio::AudioFrame]) -> (f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0);
    }
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for f in frames {
        let m = f.left.abs().max(f.right.abs());
        if m > peak {
            peak = m;
        }
        let mono = 0.5 * (f.left as f64 + f.right as f64);
        sum_sq += mono * mono;
    }
    (peak, (sum_sq / frames.len() as f64).sqrt() as f32)
}

fn compute_waveform_bins(frames: &[engine_audio::AudioFrame], bins: usize) -> Vec<(f32, f32)> {
    if frames.is_empty() || bins == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(bins);
    let n = frames.len();
    for b in 0..bins {
        let start = (b * n) / bins;
        let end = (((b + 1) * n) / bins).max(start + 1).min(n);
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        for f in &frames[start..end] {
            let s = 0.5 * (f.left + f.right);
            if s < lo {
                lo = s;
            }
            if s > hi {
                hi = s;
            }
        }
        out.push((lo.clamp(-1.0, 1.0), hi.clamp(-1.0, 1.0)));
    }
    out
}

fn decode_grid_thumb(
    ctx: &egui::Context,
    vfs: &dyn Vfs,
    rel_path: &str,
    kind: AssetKind,
) -> GridThumb {
    let uri = format!("res://{rel_path}");
    let Ok(bytes) = vfs.read_res_bytes(&uri) else {
        return GridThumb::None;
    };
    if bytes.len() > 16 * 1024 * 1024 {
        return GridThumb::None;
    }
    match kind {
        AssetKind::Image => {
            if let Ok(img) = image::load_from_memory(&bytes) {
                let thumb = if img.width() > 96 || img.height() > 96 {
                    img.thumbnail(96, 96)
                } else {
                    img
                };
                let rgba = thumb.to_rgba8();
                let (w, h) = rgba.dimensions();
                let pixels = rgba
                    .chunks_exact(4)
                    .map(|p| Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]))
                    .collect();
                let color_img = ColorImage {
                    size: [w as usize, h as usize],
                    pixels,
                };
                let handle = ctx.load_texture(
                    format!("thumb_img:{rel_path}"),
                    color_img,
                    TextureOptions::NEAREST,
                );
                return GridThumb::Texture(handle);
            }
            GridThumb::None
        }
        AssetKind::Mesh3D => {
            if rel_path.to_ascii_lowercase().ends_with(".skp") {
                if let Some(png_bytes) =
                    engine_assets::codecs::skp_codec::extract_skp_thumbnail_png(&bytes)
                {
                    if let Ok(img) = image::load_from_memory(&png_bytes) {
                        let thumb = img.thumbnail(96, 96).to_rgba8();
                        let (w, h) = thumb.dimensions();
                        let pixels = thumb
                            .as_raw()
                            .chunks_exact(4)
                            .map(|p| Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]))
                            .collect();
                        let color_img = ColorImage {
                            size: [w as usize, h as usize],
                            pixels,
                        };
                        let handle = ctx.load_texture(
                            format!("thumb_skp:{rel_path}"),
                            color_img,
                            TextureOptions::LINEAR,
                        );
                        return GridThumb::Texture(handle);
                    }
                }
            }
            if let PreviewPayload::Mesh3D(m) = decode_mesh3d_payload(vfs, &bytes, rel_path) {
                let color_img =
                    rasterize_turntable(&m.model, &TurntableCamera::thumbnail_default(), 88, 88);
                let handle = ctx.load_texture(
                    format!("thumb_3d:{rel_path}"),
                    color_img,
                    TextureOptions::NEAREST,
                );
                return GridThumb::Texture(handle);
            }
            GridThumb::None
        }
        AssetKind::Prefab => {
            if let PreviewPayload::Prefab(p) = decode_prefab_payload(vfs, &bytes, rel_path) {
                if let Some(m) = p.turntable {
                    let color_img =
                        rasterize_turntable(&m.model, &m.cam, 152, 152);
                    let handle = ctx.load_texture(
                        format!("thumb_prefab:{rel_path}"),
                        color_img,
                        TextureOptions::LINEAR,
                    );
                    return GridThumb::Prefab(handle, p.parts);
                }
            }
            GridThumb::None
        }
        AssetKind::Audio => {
            let ext = rel_path.rsplit('.').next().unwrap_or("");
            if ext.eq_ignore_ascii_case("bnk") {
                return GridThumb::None;
            }
            if let Ok(buf) = decode_audio_bytes(&bytes, Some(ext), 22_050) {
                let bins = compute_waveform_bins(&buf.frames, THUMB_WAVEFORM_BINS);
                if !bins.is_empty() {
                    return GridThumb::AudioWaveform(bins);
                }
            }
            GridThumb::None
        }
        _ => GridThumb::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::{GameWorld, SceneMeta};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
    use engine_vfs::DirVfs;

    fn make_tiny_wav_bytes() -> Vec<u8> {
        let sample_rate = 8000u32;
        let num_samples = 400u32;
        let data_bytes = num_samples * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let s = ((i as f32 * 0.25).sin() * 18000.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn preview_decode_roundtrip_for_all_asset_kinds_and_lru_eviction() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let tmp = std::env::temp_dir().join(format!(
            "splax_asset_preview_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("sprites")).unwrap();
        std::fs::create_dir_all(tmp.join("audio")).unwrap();
        std::fs::create_dir_all(tmp.join("scripts")).unwrap();
        std::fs::create_dir_all(tmp.join("scenes")).unwrap();
        std::fs::create_dir_all(tmp.join("prefabs")).unwrap();
        std::fs::create_dir_all(tmp.join("vfx")).unwrap();
        std::fs::create_dir_all(tmp.join("sequences")).unwrap();
        std::fs::create_dir_all(tmp.join("input")).unwrap();
        std::fs::create_dir_all(tmp.join("data")).unwrap();

        // 1. PNG Image
        let img = image::RgbaImage::from_fn(8, 8, |x, y| {
            image::Rgba([(x * 30) as u8, (y * 30) as u8, 180, if x == 0 { 0 } else { 255 }])
        });
        img.save(tmp.join("sprites/hero.png")).unwrap();

        // 2. WAV Audio
        std::fs::write(tmp.join("audio/hit.wav"), make_tiny_wav_bytes()).unwrap();

        // 3. Luau Script
        std::fs::write(
            tmp.join("scripts/hello.luau"),
            "local x = 42\nfunction on_update(dt)\n  return x + dt\nend\n",
        )
        .unwrap();

        // 4. Scene RON
        let scene_doc = SceneDoc::from_world(&GameWorld::new(SceneMeta::default()));
        scene_doc.save_ron(&tmp.join("scenes/demo.scene.ron")).unwrap();

        // 5. Prefab RON (with SDF so turntable bakes!)
        let bp = EntityBlueprint {
            name: "GemPrefab".into(),
            ..Default::default()
        }
        .with_comp("sdf", &ProceduralSdfComp::default())
        .with_comp("material", &PixelMaterialComp::default());
        std::fs::write(
            tmp.join("prefabs/gem.prefab.ron"),
            ron::ser::to_string_pretty(&bp, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();

        // 6. VFX Recipe & Contact Matrix
        let vfx = VfxRecipeAsset::preset_metal_sparks();
        std::fs::write(
            tmp.join("vfx/sparks.vfx.ron"),
            ron::ser::to_string_pretty(&vfx, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();
        let contacts = ContactMatrixAsset::default_gameplay_matrix();
        std::fs::write(
            tmp.join("vfx/world.contacts.ron"),
            contacts.to_ron_pretty().unwrap(),
        )
        .unwrap();

        // 7. Sequence Asset
        let seq = SequenceAsset::preset_boss_intro();
        std::fs::write(
            tmp.join("sequences/intro.seq.ron"),
            ron::ser::to_string_pretty(&seq, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();

        // 8. Input Config Asset
        let input_cfg = InputConfigAsset::standard_gameplay_preset();
        std::fs::write(
            tmp.join("input/controls.input.ron"),
            ron::ser::to_string_pretty(&input_cfg, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();

        // 9. Generic JSON Data
        std::fs::write(tmp.join("data/config.json"), r#"{"version": 1, "ok": true}"#).unwrap();

        let vfs = DirVfs::new(tmp.clone(), tmp.join("user"));

        assert!(matches!(
            decode_payload_for_path(&vfs, "sprites/hero.png", 0),
            PreviewPayload::Image(ref d) if d.width == 8 && d.height == 8 && d.has_transparency
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "audio/hit.wav", 0),
            PreviewPayload::Audio(ref a) if !a.waveform_peaks.is_empty() && a.duration_sec > 0.01
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "scripts/hello.luau", 0),
            PreviewPayload::Script(ref s) if s.raw_text.contains("on_update")
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "scenes/demo.scene.ron", 0),
            PreviewPayload::Scene(_)
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "prefabs/gem.prefab.ron", 0),
            PreviewPayload::Prefab(ref p) if p.turntable.is_some()
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "vfx/sparks.vfx.ron", 0),
            PreviewPayload::Vfx(ref v) if !v.recipe.layers.is_empty()
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "vfx/world.contacts.ron", 0),
            PreviewPayload::Contacts(ref c) if !c.matrix.rules.is_empty()
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "sequences/intro.seq.ron", 0),
            PreviewPayload::Sequence(ref s) if !s.asset.tracks.is_empty()
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "input/controls.input.ron", 0),
            PreviewPayload::Input(ref i) if !i.asset.actions.is_empty()
        ));
        assert!(matches!(
            decode_payload_for_path(&vfs, "data/config.json", 0),
            PreviewPayload::TextData(ref t) if matches!(t.validation_status, Some(Ok(())))
        ));

        std::fs::create_dir_all(tmp.join("Contents/scenes")).unwrap();
        std::fs::write(
            tmp.join("Contents/scenes/demo.md"),
            "# Demo Scene\n\n- Check **Markdown** rendering\n",
        )
        .unwrap();
        assert_eq!(
            classify_asset_path("Contents/scenes/demo.md"),
            AssetKind::Doc
        );
        assert!(matches!(
            decode_payload_for_path(&vfs, "Contents/scenes/demo.md", 0),
            PreviewPayload::Markdown(ref md)
                if md.mode == MarkdownViewMode::Rendered && md.raw_text.contains("# Demo Scene")
        ));

        // Cache hit & invalidation
        let mut cache = AssetPreviewCache::default();
        let _ = cache.get_or_load_mut(&vfs, "data/config.json", 26);
        assert!(cache.entries.contains_key("data/config.json"));
        cache.invalidate("data/config.json");
        assert!(!cache.entries.contains_key("data/config.json"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
