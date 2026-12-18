use crate::graph::PhysicalId;
use engine_render_config::render_ext::DynamicTextureFormat;
use std::collections::HashMap;

pub const MAX_DYNAMIC_TEXTURES: usize = 64;
const MAX_DYNAMIC_DIM: u32 = 4096;

pub fn dynamic_format_to_wgpu(fmt: DynamicTextureFormat) -> wgpu::TextureFormat {
    match fmt {
        DynamicTextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        DynamicTextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        DynamicTextureFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        DynamicTextureFormat::R8Unorm => wgpu::TextureFormat::R8Unorm,
        DynamicTextureFormat::R32Float => wgpu::TextureFormat::R32Float,
    }
}

pub struct DynamicTextureEntry {
    pub name: String,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub format: DynamicTextureFormat,
    pub wgpu_format: wgpu::TextureFormat,
    pub physical_id: PhysicalId,
    pub generation: u64,
    /// Monotonically incremented whenever texel contents are uploaded/modified in-place
    /// (keeps `generation` stable for `BindGroupCache` while alerting `LightTextureArray` mipgen).
    pub content_version: u64,
    pub persistent_cache: bool,
    pub last_used_tick: u64,
}

struct FallbackTex {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    physical_id: PhysicalId,
}

/// Manages up to 64 named runtime textures (static decoded assets, video frames, UI/Camera RTT, and Luau/plugin uploads).
pub struct DynamicTexturePool {
    slots: HashMap<String, DynamicTextureEntry>,
    tick: u64,
    fallback_white: Option<FallbackTex>,
    fallback_black: Option<FallbackTex>,
    linear_sampler: Option<wgpu::Sampler>,
    nearest_sampler: Option<wgpu::Sampler>,
    linear_sampler_id: PhysicalId,
    nearest_sampler_id: PhysicalId,
}

impl Default for DynamicTexturePool {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicTexturePool {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
            tick: 1,
            fallback_white: None,
            fallback_black: None,
            linear_sampler: None,
            nearest_sampler: None,
            linear_sampler_id: PhysicalId::next(),
            nearest_sampler_id: PhysicalId::next(),
        }
    }

    pub fn ensure_fallbacks(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.fallback_white.is_none() {
            self.fallback_white = Some(Self::create_1x1(
                device,
                queue,
                "dyn_fallback_white",
                [255, 255, 255, 255],
            ));
        }
        if self.fallback_black.is_none() {
            self.fallback_black = Some(Self::create_1x1(
                device,
                queue,
                "dyn_fallback_black",
                [0, 0, 0, 255],
            ));
        }
        if self.linear_sampler.is_none() {
            self.linear_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("dyn_tex_linear_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }));
        }
        if self.nearest_sampler.is_none() {
            self.nearest_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("dyn_tex_nearest_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));
        }
    }

    fn create_1x1(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        rgba: [u8; 4],
    ) -> FallbackTex {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        FallbackTex {
            _texture: texture,
            view,
            physical_id: PhysicalId::next(),
        }
    }

    pub fn linear_sampler(&self) -> Option<(&wgpu::Sampler, PhysicalId)> {
        self.linear_sampler
            .as_ref()
            .map(|s| (s, self.linear_sampler_id))
    }

    pub fn nearest_sampler(&self) -> Option<(&wgpu::Sampler, PhysicalId)> {
        self.nearest_sampler
            .as_ref()
            .map(|s| (s, self.nearest_sampler_id))
    }

    pub fn white_fallback(&self) -> Option<(&wgpu::TextureView, PhysicalId, u64)> {
        self.fallback_white
            .as_ref()
            .map(|f| (&f.view, f.physical_id, 0))
    }

    pub fn black_fallback(&self) -> Option<(&wgpu::TextureView, PhysicalId, u64)> {
        self.fallback_black
            .as_ref()
            .map(|f| (&f.view, f.physical_id, 0))
    }

    pub fn get(&self, name: &str) -> Option<&DynamicTextureEntry> {
        let key = normalize_slot_name(name);
        self.slots.get(key)
    }

    pub fn contains(&self, name: &str) -> bool {
        let key = normalize_slot_name(name);
        self.slots.contains_key(key)
    }

    /// Increment `content_version` when a slot's GPU texture is updated externally (e.g. RTT render or Web `<video>` copy).
    pub fn mark_content_dirty(&mut self, name: &str) {
        let key = normalize_slot_name(name);
        if let Some(entry) = self.slots.get_mut(key) {
            entry.content_version = entry.content_version.wrapping_add(1).max(1);
        }
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn get_view_or_white(&self, name: Option<&str>) -> Option<(&wgpu::TextureView, PhysicalId, u64)> {
        if let Some(n) = name {
            if let Some(e) = self.get(n) {
                return Some((&e.view, e.physical_id, e.generation));
            }
        }
        self.white_fallback()
    }

    pub fn get_view_or_black(&self, name: Option<&str>) -> Option<(&wgpu::TextureView, PhysicalId, u64)> {
        if let Some(n) = name {
            if let Some(e) = self.get(n) {
                return Some((&e.view, e.physical_id, e.generation));
            }
        }
        self.black_fallback()
    }

    pub fn ensure_slot(
        &mut self,
        device: &wgpu::Device,
        name: &str,
        width: u32,
        height: u32,
        format: DynamicTextureFormat,
    ) -> Result<&DynamicTextureEntry, String> {
        self.ensure_slot_internal(device, name, width, height, format, false)
    }

    pub fn ensure_persistent_slot(
        &mut self,
        device: &wgpu::Device,
        name: &str,
        width: u32,
        height: u32,
        format: DynamicTextureFormat,
    ) -> Result<&DynamicTextureEntry, String> {
        self.ensure_slot_internal(device, name, width, height, format, true)
    }

    fn ensure_slot_internal(
        &mut self,
        device: &wgpu::Device,
        name: &str,
        width: u32,
        height: u32,
        format: DynamicTextureFormat,
        persistent_cache: bool,
    ) -> Result<&DynamicTextureEntry, String> {
        let key = normalize_slot_name(name).trim().to_string();
        if key.is_empty() {
            return Err("Dynamic texture slot name cannot be empty".to_string());
        }
        let w = width.clamp(1, MAX_DYNAMIC_DIM);
        let h = height.clamp(1, MAX_DYNAMIC_DIM);
        self.tick = self.tick.saturating_add(1);
        let cur_tick = self.tick;

        let needs_recreate = match self.slots.get(&key) {
            Some(e) => e.width != w || e.height != h || e.format != format,
            None => true,
        };

        if !needs_recreate {
            let entry = self.slots.get_mut(&key).unwrap();
            entry.last_used_tick = cur_tick;
            if persistent_cache {
                entry.persistent_cache = true;
            }
            return Ok(self.slots.get(&key).unwrap());
        }

        // Enforce 64-slot pool limit via LRU eviction before inserting a new key
        if !self.slots.contains_key(&key) && self.slots.len() >= MAX_DYNAMIC_TEXTURES {
            if let Some(evict_key) = self
                .slots
                .iter()
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(k, _)| k.clone())
            {
                self.slots.remove(&evict_key);
            }
        }

        let wgpu_format = dynamic_format_to_wgpu(format);
        // Never add STORAGE_BINDING to sRGB or R8 formats (WebGPU Core compliance).
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        if matches!(
            format,
            DynamicTextureFormat::Rgba8Unorm
                | DynamicTextureFormat::Rgba16Float
                | DynamicTextureFormat::R32Float
        ) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }

        let label = format!("dyn_tex:{key}");
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let next_gen = self
            .slots
            .get(&key)
            .map(|e| e.generation.saturating_add(1))
            .unwrap_or(1);
        let physical_id = PhysicalId::next();
        self.slots.insert(
            key.clone(),
            DynamicTextureEntry {
                name: key.clone(),
                texture,
                view,
                width: w,
                height: h,
                format,
                wgpu_format,
                physical_id,
                generation: next_gen,
                content_version: 1,
                persistent_cache,
                last_used_tick: cur_tick,
            },
        );
        Ok(self.slots.get(&key).unwrap())
    }

    pub fn upload_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        width: u32,
        height: u32,
        srgb: bool,
        data: &[u8],
    ) -> Result<(), String> {
        let w = width.clamp(1, MAX_DYNAMIC_DIM);
        let h = height.clamp(1, MAX_DYNAMIC_DIM);
        let expected = (w as usize) * (h as usize) * 4;
        if data.len() < expected {
            return Err(format!(
                "upload_rgba8({name}): expected at least {expected} bytes for {w}x{h}, got {}",
                data.len()
            ));
        }
        let fmt = if srgb {
            DynamicTextureFormat::Rgba8UnormSrgb
        } else {
            DynamicTextureFormat::Rgba8Unorm
        };
        let entry = self.ensure_slot(device, name, w, h, fmt)?;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data[..expected],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.mark_content_dirty(name);
        Ok(())
    }

    pub fn upload_r8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<(), String> {
        let w = width.clamp(1, MAX_DYNAMIC_DIM);
        let h = height.clamp(1, MAX_DYNAMIC_DIM);
        let expected = (w as usize) * (h as usize);
        if data.len() < expected {
            return Err(format!(
                "upload_r8({name}): expected at least {expected} bytes for {w}x{h}, got {}",
                data.len()
            ));
        }
        let entry = self.ensure_slot(device, name, w, h, DynamicTextureFormat::R8Unorm)?;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data[..expected],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.mark_content_dirty(name);
        Ok(())
    }

    pub fn load_image_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        bytes: &[u8],
        persistent_cache: bool,
    ) -> Result<(u32, u32), String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode image for '{name}': {e}"))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        self.ensure_slot_internal(
            device,
            name,
            w,
            h,
            DynamicTextureFormat::Rgba8UnormSrgb,
            persistent_cache,
        )?;
        let entry = self
            .get(name)
            .ok_or_else(|| format!("Dynamic slot '{name}' missing after ensure_slot"))?;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.mark_content_dirty(name);
        Ok((w, h))
    }

    /// Rasterizes a monospaced 5x7 bitmap ASCII terminal grid (`6x8` px per cell) into a dynamic RGBA8 sRGB texture.
    pub fn draw_text_grid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        cols: u32,
        rows: u32,
        cells: &[u8],
        fg: [u8; 4],
        bg: [u8; 4],
    ) -> Result<(), String> {
        let c = cols.clamp(1, 256);
        let r = rows.clamp(1, 128);
        let cell_w = 6u32;
        let cell_h = 8u32;
        let tex_w = c * cell_w;
        let tex_h = r * cell_h;
        let mut pixels = vec![0u8; (tex_w * tex_h * 4) as usize];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&bg);
        }

        for row in 0..r {
            for col in 0..c {
                let idx = (row * c + col) as usize;
                let ch = *cells.get(idx).unwrap_or(&b' ');
                let glyph = ascii_5x7_rows(ch);
                let base_x = col * cell_w;
                let base_y = row * cell_h;
                for gy in 0..7u32 {
                    let bits = glyph[gy as usize];
                    for gx in 0..5u32 {
                        if ((bits >> (4 - gx)) & 1) != 0 {
                            let px_x = base_x + gx;
                            let px_y = base_y + gy;
                            let off = ((px_y * tex_w + px_x) * 4) as usize;
                            pixels[off..off + 4].copy_from_slice(&fg);
                        }
                    }
                }
            }
        }

        self.upload_rgba8(device, queue, name, tex_w, tex_h, true, &pixels)
    }

    pub fn remove(&mut self, name: &str) -> bool {
        let key = normalize_slot_name(name);
        self.slots.remove(key).is_some()
    }

    pub fn clear_transient(&mut self) {
        self.slots.retain(|_, entry| entry.persistent_cache);
    }

    pub fn clear_all(&mut self) {
        self.slots.clear();
    }
}

pub fn normalize_slot_name(name: &str) -> &str {
    name.trim().strip_prefix("dyn://").unwrap_or(name.trim())
}

/// Compact built-in 5x7 ASCII font bitmap table (row-major 5-bit rows, MSB = left pixel).
fn ascii_5x7_rows(ch: u8) -> [u8; 7] {
    match ch {
        b' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'&' => [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D],
        b'\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'*' => [0x04, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x04],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b'/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x0E, 0x11, 0x01, 0x0E, 0x01, 0x11, 0x0E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        b';' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        b'?' => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
        b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        b'A' | b'a' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' | b'b' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' | b'c' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' | b'd' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' | b'e' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' | b'f' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' | b'g' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' | b'h' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' | b'i' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' | b'j' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' | b'k' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' | b'l' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' | b'm' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' | b'n' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' | b'o' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' | b'p' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' | b'q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' | b'r' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' | b's' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' | b't' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' | b'u' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' | b'v' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' | b'w' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' | b'x' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' | b'y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' | b'z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b'\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'{' => [0x06, 0x04, 0x04, 0x08, 0x04, 0x04, 0x06],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'}' => [0x0C, 0x04, 0x04, 0x02, 0x04, 0x04, 0x0C],
        b'~' => [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x15, 0x11, 0x15, 0x11, 0x1F],
    }
}
