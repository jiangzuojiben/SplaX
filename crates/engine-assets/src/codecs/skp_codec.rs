//! Pure-Rust SketchUp (`.skp`, 2021+ VFF-ZIP + `model.dat` TLV) decoder.
//!
//! Zero external SDK or third-party ZIP/XML crates required:
//! - Parses SketchUp 2021+ VFF header (`FF FE FF 0E` + UTF-16LE version) & embedded ZIP container
//!   using `flate2::read::DeflateDecoder`.
//! - Decodes `model.dat` binary Tag-Length-Value (TLV) tree: Vertices (`2500`), Edges (`3000`),
//!   Faces (`3500`) with outer + inner hole Loops (`4500`/`4000`), Materials (`13000`),
//!   Component Definitions (`5500`), Component Instances (`6500`), and Groups (`7500`).
//! - Loads material colors, opacity, and embedded textures from `materials/*/material.xml`.
//! - Performs 2D plane projection, Eberly hole bridging, and ear-clipping triangulation for
//!   arbitrary concave polygons with holes.
//! - Converts SketchUp Right-Handed Z-up inches (`1 in = 0.0254 m`) into SplaX Right-Handed Y-up
//!   meters `(x, z, -y)` and bakes crisp surface splats via `bake_mesh_primitives_to_splats`.

use crate::codecs::mesh_to_splats::{
    AlphaMode, MeshPrimitive, TextureBinding, TextureImage, bake_mesh_primitives_to_splats,
    srgb_f32_to_linear,
};
use crate::codecs::{AssetImportOptions, convert_pos};
use engine_splat::types::{FootprintShape, MaterialGpu, WorldBuffer};
use flate2::read::DeflateDecoder;
use glam::{DMat3, DMat4, DVec2, DVec3, Vec2, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::sync::Arc;

/// Exact international inch to meter conversion factor (`1 in = 0.0254 m`).
const INCHES_TO_METERS: f64 = 0.0254;
/// Safety cap on decompressed bytes for any single ZIP entry inside a `.skp` archive.
const MAX_ZIP_ENTRY_BYTES: usize = 128 * 1024 * 1024;
/// Safety cap on nested component/group recursion depth.
const MAX_INSTANCE_DEPTH: usize = 24;
/// Safety cap on total emitted triangles across expanded instances.
const MAX_SKP_TRIANGLES: usize = 2_500_000;

// SketchUp 2021+ `model.dat` TLV Tag constants
const TAG_MODEL_ROOT: u16 = 500;
const TAG_MODEL_ENTITIES: u16 = 502;
const TAG_MODEL_MATERIALS: u16 = 503;
const TAG_MODEL_DEFINITIONS: u16 = 505;

const TAG_ENTITY_BASE: u16 = 1500;
const TAG_ENTITY_ID: u16 = 1502;

const TAG_DRAWING_ELEM: u16 = 2000;
const TAG_DRAWING_FRONT_MAT: u16 = 2001;
const TAG_DRAWING_FLAGS: u16 = 2003;

const TAG_VERTEX: u16 = 2500;
const TAG_VERTEX_POS: u16 = 2501;

const TAG_EDGE: u16 = 3000;
const TAG_EDGE_START_VERT: u16 = 3001;
const TAG_EDGE_END_VERT: u16 = 3002;

const TAG_FACE: u16 = 3500;
const TAG_FACE_PLANE: u16 = 3501;
const TAG_FACE_LOOPS: u16 = 3502;
const TAG_FACE_BACK_MAT: u16 = 3503;

const TAG_EDGE_USE: u16 = 4000;
const TAG_EDGE_USE_EDGE_ID: u16 = 4001;
const TAG_EDGE_USE_REVERSED: u16 = 4002;

const TAG_LOOP: u16 = 4500;
const TAG_LOOP_EDGE_USES: u16 = 4501;

const TAG_ENTITIES: u16 = 5000;
const TAG_ENTITIES_VERTICES: u16 = 5001;
const TAG_ENTITIES_EDGES: u16 = 5002;
const TAG_ENTITIES_FACES: u16 = 5003;
const TAG_ENTITIES_INSTANCES: u16 = 5004;
const TAG_ENTITIES_GROUPS: u16 = 5005;

const TAG_COMP_DEF: u16 = 5500;
const TAG_COMP_DEF_NAME: u16 = 5502;

const TAG_DEF_LIST: u16 = 6000;
const TAG_DEF_LIST_ITEMS: u16 = 6001;

const TAG_COMP_INSTANCE: u16 = 6500;
const TAG_COMP_INST_TRANSFORM: u16 = 6502;
const TAG_COMP_INST_DEF_ID: u16 = 6503;

const TAG_GROUP: u16 = 7500;

const TAG_MAT_LIST: u16 = 12500;
const TAG_MAT_LIST_ITEMS: u16 = 12501;
const TAG_MATERIAL: u16 = 13000;
const TAG_MATERIAL_NAME: u16 = 13004;

// ═══════════════════════════════════════════════════════════════════════════
// Minimal Pure-Rust ZIP Container Reader (Store + Deflate via `flate2`)
// ═══════════════════════════════════════════════════════════════════════════

struct ZipEntryMeta {
    name: String,
    compression_method: u16,
    compressed_size: usize,
    uncompressed_size: usize,
    local_header_offset: usize,
}

struct MiniZip<'a> {
    slice: &'a [u8],
    entries: Vec<ZipEntryMeta>,
}

impl<'a> MiniZip<'a> {
    fn open(slice: &'a [u8]) -> Result<Self, String> {
        if slice.len() < 22 {
            return Err("ZIP container truncated (<22 bytes)".to_string());
        }
        // Locate End of Central Directory (PK\x05\x06) searching backward from end (up to 64KB comment).
        let search_start = slice.len().saturating_sub(65557);
        let mut eocd_off = None;
        let mut pos = slice.len() - 22;
        loop {
            if slice[pos..pos + 4] == [0x50, 0x4B, 0x05, 0x06] {
                let comment_len = u16::from_le_bytes([slice[pos + 20], slice[pos + 21]]) as usize;
                if pos + 22 + comment_len <= slice.len() {
                    eocd_off = Some(pos);
                    break;
                }
            }
            if pos == search_start {
                break;
            }
            pos -= 1;
        }
        let eocd = eocd_off.ok_or("Invalid SketchUp ZIP container: missing EOCD signature")?;
        let cd_entries = u16::from_le_bytes([slice[eocd + 10], slice[eocd + 11]]) as usize;
        let cd_size =
            u32::from_le_bytes(slice[eocd + 12..eocd + 16].try_into().unwrap()) as usize;
        let cd_offset =
            u32::from_le_bytes(slice[eocd + 16..eocd + 20].try_into().unwrap()) as usize;

        if cd_offset.saturating_add(cd_size) > slice.len() {
            return Err("Invalid SketchUp ZIP central directory bounds".to_string());
        }

        let mut entries = Vec::with_capacity(cd_entries);
        let mut cur = cd_offset;
        let cd_end = cd_offset + cd_size;
        while cur + 46 <= cd_end {
            if slice[cur..cur + 4] != [0x50, 0x4B, 0x01, 0x02] {
                break;
            }
            let method = u16::from_le_bytes([slice[cur + 10], slice[cur + 11]]);
            let mut comp_sz =
                u32::from_le_bytes(slice[cur + 20..cur + 24].try_into().unwrap()) as usize;
            let mut uncomp_sz =
                u32::from_le_bytes(slice[cur + 24..cur + 28].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes([slice[cur + 28], slice[cur + 29]]) as usize;
            let extra_len = u16::from_le_bytes([slice[cur + 30], slice[cur + 31]]) as usize;
            let comment_len = u16::from_le_bytes([slice[cur + 32], slice[cur + 33]]) as usize;
            let mut local_off =
                u32::from_le_bytes(slice[cur + 42..cur + 46].try_into().unwrap()) as usize;

            let name_start = cur + 46;
            let extra_start = name_start + name_len;
            let next_cur = extra_start + extra_len + comment_len;
            if next_cur > cd_end {
                break;
            }

            // Handle optional ZIP64 Extended Information Extra Field (header ID 0x0001)
            if comp_sz == 0xFFFF_FFFF || uncomp_sz == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
                let extra = &slice[extra_start..extra_start + extra_len];
                let mut ep = 0usize;
                while ep + 4 <= extra.len() {
                    let hid = u16::from_le_bytes([extra[ep], extra[ep + 1]]);
                    let hlen = u16::from_le_bytes([extra[ep + 2], extra[ep + 3]]) as usize;
                    if ep + 4 + hlen > extra.len() {
                        break;
                    }
                    if hid == 0x0001 {
                        let mut f = ep + 4;
                        if uncomp_sz == 0xFFFF_FFFF && f + 8 <= ep + 4 + hlen {
                            uncomp_sz =
                                u64::from_le_bytes(extra[f..f + 8].try_into().unwrap()) as usize;
                            f += 8;
                        }
                        if comp_sz == 0xFFFF_FFFF && f + 8 <= ep + 4 + hlen {
                            comp_sz =
                                u64::from_le_bytes(extra[f..f + 8].try_into().unwrap()) as usize;
                            f += 8;
                        }
                        if local_off == 0xFFFF_FFFF && f + 8 <= ep + 4 + hlen {
                            local_off =
                                u64::from_le_bytes(extra[f..f + 8].try_into().unwrap()) as usize;
                        }
                        break;
                    }
                    ep += 4 + hlen;
                }
            }

            let name = String::from_utf8_lossy(&slice[name_start..extra_start]).replace('\\', "/");
            entries.push(ZipEntryMeta {
                name,
                compression_method: method,
                compressed_size: comp_sz,
                uncompressed_size: uncomp_sz,
                local_header_offset: local_off,
            });
            cur = next_cur;
        }
        Ok(Self { slice, entries })
    }

    fn read_entry_by_index(&self, idx: usize) -> Result<Vec<u8>, String> {
        let e = self
            .entries
            .get(idx)
            .ok_or("ZIP entry index out of range")?;
        if e.uncompressed_size > MAX_ZIP_ENTRY_BYTES {
            return Err(format!(
                "ZIP entry '{}' uncompressed size {} exceeds safety cap",
                e.name, e.uncompressed_size
            ));
        }
        let lo = e.local_header_offset;
        if lo + 30 > self.slice.len() || self.slice[lo..lo + 4] != [0x50, 0x4B, 0x03, 0x04] {
            return Err(format!("Corrupt ZIP local file header for '{}'", e.name));
        }
        let lname = u16::from_le_bytes([self.slice[lo + 26], self.slice[lo + 27]]) as usize;
        let lextra = u16::from_le_bytes([self.slice[lo + 28], self.slice[lo + 29]]) as usize;
        let data_start = lo + 30 + lname + lextra;
        let data_end = data_start.saturating_add(e.compressed_size);
        if data_end > self.slice.len() {
            return Err(format!("Truncated ZIP payload for '{}'", e.name));
        }
        let raw = &self.slice[data_start..data_end];
        match e.compression_method {
            0 => Ok(raw.to_vec()),
            8 => {
                let mut dec = DeflateDecoder::new(raw).take((MAX_ZIP_ENTRY_BYTES + 1) as u64);
                let mut out = Vec::with_capacity(e.uncompressed_size.min(4 * 1024 * 1024));
                dec.read_to_end(&mut out)
                    .map_err(|err| format!("Deflate decode error for '{}': {err}", e.name))?;
                if out.len() > MAX_ZIP_ENTRY_BYTES {
                    return Err(format!("ZIP entry '{}' exceeded safety decompression cap", e.name));
                }
                Ok(out)
            }
            other => Err(format!(
                "Unsupported ZIP compression method {other} for '{}'",
                e.name
            )),
        }
    }

    fn read_entry(&self, target_name: &str) -> Option<Result<Vec<u8>, String>> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.name.eq_ignore_ascii_case(target_name))?;
        Some(self.read_entry_by_index(idx))
    }
}

/// Locate the embedded ZIP stream inside a SketchUp 2021+ `.skp` buffer.
fn locate_skp_zip_offset(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < 32 {
        return Err("SketchUp .skp file is too small".to_string());
    }
    if bytes.starts_with(&[0x50, 0x4B, 0x03, 0x04]) {
        return Ok(0);
    }
    let is_skp_magic = bytes.starts_with(&[0xFF, 0xFE, 0xFF]);
    // Search within the first 512 bytes for the VFF -> ZIP boundary (`PK\x03\x04`).
    let scan_limit = bytes.len().min(512).saturating_sub(4);
    for i in 0..=scan_limit {
        if bytes[i..i + 4] == [0x50, 0x4B, 0x03, 0x04] {
            return Ok(i);
        }
    }
    if is_skp_magic {
        let ver = inspect_skp_version(bytes).unwrap_or_else(|| "pre-2021".to_string());
        return Err(format!(
            "Legacy SketchUp .skp format ({ver}) detected. SplaX natively parses SketchUp 2021+ VFF-ZIP .skp files directly; please re-save this file in SketchUp 2021+ or export as .glb/.obj."
        ));
    }
    Err("File is not a valid SketchUp (.skp) model".to_string())
}

/// Extract SketchUp version string from a `.skp` header (e.g. `"22.0.316"`).
pub fn inspect_skp_version(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 40 || !bytes.starts_with(&[0xFF, 0xFE, 0xFF]) {
        return None;
    }
    // Find second `FF FE FF <len>` UTF-16LE string `{22.0.316}` inside first 128 bytes.
    let limit = bytes.len().min(128);
    let mut i = 4usize;
    while i + 4 < limit {
        if bytes[i] == 0xFF && bytes[i + 1] == 0xFE && bytes[i + 2] == 0xFF {
            let chars = bytes[i + 3] as usize;
            let start = i + 4;
            let end = start + chars * 2;
            if end <= bytes.len() && chars > 0 && chars < 32 {
                let mut u16s = Vec::with_capacity(chars);
                for chunk in bytes[start..end].chunks_exact(2) {
                    u16s.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                let s = String::from_utf16_lossy(&u16s);
                let trimmed = s.trim_matches(|c| c == '{' || c == '}').trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        i += 1;
    }
    None
}

/// Fast zero-parse extraction of the embedded PNG preview thumbnail inside a SketchUp 2021+ `.skp` file.
pub fn extract_skp_thumbnail_png(bytes: &[u8]) -> Option<Vec<u8>> {
    let pk_off = locate_skp_zip_offset(bytes).ok()?;
    let zip = MiniZip::open(&bytes[pk_off..]).ok()?;
    for cand in ["meta/preview_thumbnail.png", "meta/model_thumbnail.png"] {
        if let Some(Ok(png)) = zip.read_entry(cand) {
            if png.starts_with(&[0x89, b'P', b'N', b'G']) {
                return Some(png);
            }
        }
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// SketchUp Material XML Parser
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
struct SkpMaterialDef {
    #[allow(dead_code)]
    name: String,
    rgba_linear: [f32; 4],
    alpha_mode: AlphaMode,
    texture: Option<TextureBinding>,
    /// Texture physical scale in SketchUp inches `(x_scale, y_scale)`.
    tex_scale_in: [f64; 2],
}

impl Default for SkpMaterialDef {
    fn default() -> Self {
        let g = srgb_f32_to_linear(0.84);
        Self {
            name: String::new(),
            rgba_linear: [g, g, g, 1.0],
            alpha_mode: AlphaMode::Opaque,
            texture: None,
            tex_scale_in: [12.0, 12.0],
        }
    }
}

fn extract_xml_attr<'a>(xml: &'a str, attr_name: &str) -> Option<String> {
    let needle = format!("{attr_name}=\"");
    let start = xml.find(&needle)? + needle.len();
    let rest = &xml[start..];
    let end = rest.find('"')?;
    let raw = &rest[..end];
    Some(
        raw.replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'"),
    )
}

fn load_zip_materials(zip: &MiniZip<'_>, max_texture_dim: u32) -> HashMap<String, SkpMaterialDef> {
    let mut out = HashMap::new();
    for (idx, entry) in zip.entries.iter().enumerate() {
        let lower = entry.name.to_ascii_lowercase();
        if !lower.starts_with("materials/") || !lower.ends_with("/material.xml") {
            continue;
        }
        let Ok(xml_bytes) = zip.read_entry_by_index(idx) else {
            continue;
        };
        let xml = String::from_utf8_lossy(&xml_bytes);
        let folder = entry
            .name
            .trim_end_matches("/material.xml")
            .trim_end_matches("/MATERIAL.XML");
        let folder_name = folder.rsplit('/').next().unwrap_or("").to_string();
        let name = extract_xml_attr(&xml, "name").unwrap_or_else(|| folder_name.clone());

        let r = extract_xml_attr(&xml, "colorRed")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(214.0)
            / 255.0;
        let g = extract_xml_attr(&xml, "colorGreen")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(214.0)
            / 255.0;
        let b = extract_xml_attr(&xml, "colorBlue")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(214.0)
            / 255.0;
        let use_trans = extract_xml_attr(&xml, "useTrans")
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let trans = extract_xml_attr(&xml, "trans")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.05, 1.0);
        let alpha = if use_trans || trans < 0.99 { trans } else { 1.0 };
        let has_tex = extract_xml_attr(&xml, "hasTexture")
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let mut texture: Option<TextureBinding> = None;
        let mut tex_scale_in = [39.3700787, 39.3700787]; // 1 meter default in inches
        if has_tex {
            if let Some(xs) = extract_xml_attr(&xml, "xScale").and_then(|s| s.parse::<f64>().ok()) {
                if xs.is_finite() && xs.abs() > 1e-4 {
                    tex_scale_in[0] = xs.abs();
                }
            }
            if let Some(ys) = extract_xml_attr(&xml, "yScale").and_then(|s| s.parse::<f64>().ok()) {
                if ys.is_finite() && ys.abs() > 1e-4 {
                    tex_scale_in[1] = ys.abs();
                }
            }
            // Try `textureFilename` or `<mat:image path="./...">` inside the same folder
            let mut tex_candidates = Vec::new();
            if let Some(tf) = extract_xml_attr(&xml, "textureFilename") {
                let clean = tf.replace('\\', "/");
                let fname = clean.rsplit('/').next().unwrap_or(&clean);
                tex_candidates.push(format!("{folder}/{fname}"));
            }
            if let Some(ip) = extract_xml_attr(&xml, "path") {
                let clean = ip.replace('\\', "/");
                let rel = clean.trim_start_matches("./");
                tex_candidates.push(format!("{folder}/{rel}"));
            }
            for cand in tex_candidates {
                if let Some(Ok(img_bytes)) = zip.read_entry(&cand) {
                    if let Ok(img) =
                        TextureImage::from_image_bytes_resized(&img_bytes, max_texture_dim)
                    {
                        texture = Some(TextureBinding::from_arc(Arc::new(img)));
                        break;
                    }
                }
            }
        }

        let alpha_mode = if alpha < 0.99 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        let rgba_linear = if texture.is_some() {
            // Preserve true texture color (SketchUp `colorizeType=0` uses the texture directly)
            [1.0, 1.0, 1.0, alpha]
        } else {
            [
                srgb_f32_to_linear(r.clamp(0.0, 1.0)),
                srgb_f32_to_linear(g.clamp(0.0, 1.0)),
                srgb_f32_to_linear(b.clamp(0.0, 1.0)),
                alpha,
            ]
        };

        let def = SkpMaterialDef {
            name: name.clone(),
            rgba_linear,
            alpha_mode,
            texture,
            tex_scale_in,
        };
        out.insert(name, def.clone());
        if !folder_name.is_empty() {
            out.entry(folder_name).or_insert(def);
        }
    }
    out
}

// ═══════════════════════════════════════════════════════════════════════════
// SketchUp 2021+ `model.dat` TLV Parser
// ═══════════════════════════════════════════════════════════════════════════

struct TlvIter<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> TlvIter<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
}

impl<'a> Iterator for TlvIter<'a> {
    type Item = (u16, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos + 6 > self.buf.len() {
            return None;
        }
        let tag = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        let len = u32::from_le_bytes([
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
            self.buf[self.pos + 4],
            self.buf[self.pos + 5],
        ]) as usize;
        let payload_start = self.pos + 6;
        let payload_end = payload_start.checked_add(len)?;
        if payload_end > self.buf.len() {
            return None;
        }
        self.pos = payload_end;
        Some((tag, &self.buf[payload_start..payload_end]))
    }
}

/// Decode SketchUp's compact variable-length little-endian unsigned entity ID (`1..=8` bytes).
#[inline]
fn read_var_id(payload: &[u8]) -> Option<u64> {
    if payload.is_empty() || payload.len() > 8 {
        return None;
    }
    let mut v = 0u64;
    for (i, &b) in payload.iter().enumerate() {
        v |= (b as u64) << (8 * i);
    }
    Some(v)
}

#[inline]
fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn parse_entity_base_id(buf: &[u8]) -> Option<u64> {
    for (tag, payload) in TlvIter::new(buf) {
        if tag == TAG_ENTITY_ID {
            return read_var_id(payload);
        }
        if tag == TAG_ENTITY_BASE || tag == TAG_DRAWING_ELEM {
            if let Some(id) = parse_entity_base_id(payload) {
                return Some(id);
            }
        }
    }
    None
}

#[derive(Default)]
struct DrawingElementMeta {
    entity_id: Option<u64>,
    front_mat_id: Option<u64>,
    hidden: bool,
}

fn parse_drawing_element(buf: &[u8]) -> DrawingElementMeta {
    let mut meta = DrawingElementMeta::default();
    for (tag, payload) in TlvIter::new(buf) {
        match tag {
            TAG_ENTITY_BASE => {
                meta.entity_id = parse_entity_base_id(payload);
            }
            TAG_DRAWING_FRONT_MAT => {
                meta.front_mat_id = read_var_id(payload);
            }
            TAG_DRAWING_FLAGS if !payload.is_empty() => {
                // Bit 0 = hidden in SketchUp DrawingElement flags
                meta.hidden = (payload[0] & 0x01) != 0;
            }
            _ => {}
        }
    }
    meta
}

/// Parse SketchUp 13-double compact affine transformation (`6502`, 104 bytes) into `DMat4`.
fn parse_skp_transform(payload: &[u8]) -> DMat4 {
    if payload.len() < 104 {
        return DMat4::IDENTITY;
    }
    let m: [f64; 13] = std::array::from_fn(|i| read_f64_le(payload, i * 8));
    let w = if m[12].is_finite() && m[12].abs() > 1e-12 {
        m[12]
    } else {
        1.0
    };
    let inv_w = 1.0 / w;
    // SketchUp 2021+ `6502` stores a row-major 3x3 linear matrix in `m[0..9]`,
    // translation `(tx, ty, tz)` in `m[9..12]`, and homogeneous scale divisor `w` in `m[12]`:
    //   x' = (m[0]*x + m[1]*y + m[2]*z + m[9])  / w
    //   y' = (m[3]*x + m[4]*y + m[5]*z + m[10]) / w
    //   z' = (m[6]*x + m[7]*y + m[8]*z + m[11]) / w
    // Convert to glam column-major `DMat4`:
    DMat4::from_cols_array(&[
        m[0] * inv_w,
        m[3] * inv_w,
        m[6] * inv_w,
        0.0,
        m[1] * inv_w,
        m[4] * inv_w,
        m[7] * inv_w,
        0.0,
        m[2] * inv_w,
        m[5] * inv_w,
        m[8] * inv_w,
        0.0,
        m[9] * inv_w,
        m[10] * inv_w,
        m[11] * inv_w,
        1.0,
    ])
}

struct SkpFace {
    front_mat_id: Option<u64>,
    back_mat_id: Option<u64>,
    hidden: bool,
    plane_normal: DVec3,
    /// Ordered loops of `(edge_id, reversed)` pairs.
    loops: Vec<Vec<(u64, bool)>>,
}

struct SkpInstance {
    def_id: u64,
    transform: DMat4,
    mat_id: Option<u64>,
    hidden: bool,
}

#[derive(Default)]
struct SkpEntities {
    entity_id: Option<u64>,
    vertices: HashMap<u64, DVec3>,
    edges: HashMap<u64, (u64, u64)>,
    faces: Vec<SkpFace>,
    instances: Vec<SkpInstance>,
}

struct SkpComponentDef {
    name: String,
    entities: SkpEntities,
}

fn parse_instance_node(buf: &[u8]) -> Option<SkpInstance> {
    let mut meta = DrawingElementMeta::default();
    let mut transform = DMat4::IDENTITY;
    let mut def_id = None;
    for (tag, payload) in TlvIter::new(buf) {
        match tag {
            TAG_DRAWING_ELEM => meta = parse_drawing_element(payload),
            TAG_COMP_INST_TRANSFORM => transform = parse_skp_transform(payload),
            TAG_COMP_INST_DEF_ID => def_id = read_var_id(payload),
            _ => {}
        }
    }
    Some(SkpInstance {
        def_id: def_id?,
        transform,
        mat_id: meta.front_mat_id,
        hidden: meta.hidden,
    })
}

fn parse_entities_block(buf: &[u8]) -> SkpEntities {
    let mut ent = SkpEntities::default();
    for (tag, payload) in TlvIter::new(buf) {
        match tag {
            TAG_DRAWING_ELEM => {
                ent.entity_id = parse_drawing_element(payload).entity_id;
            }
            TAG_ENTITIES_VERTICES => {
                for (vt, vp) in TlvIter::new(payload) {
                    if vt != TAG_VERTEX {
                        continue;
                    }
                    let mut vid = None;
                    let mut pos = None;
                    for (ft, fp) in TlvIter::new(vp) {
                        match ft {
                            TAG_ENTITY_BASE => vid = parse_entity_base_id(fp),
                            TAG_VERTEX_POS if fp.len() >= 24 => {
                                pos = Some(DVec3::new(
                                    read_f64_le(fp, 0),
                                    read_f64_le(fp, 8),
                                    read_f64_le(fp, 16),
                                ));
                            }
                            _ => {}
                        }
                    }
                    if let (Some(id), Some(p)) = (vid, pos) {
                        if p.is_finite() {
                            ent.vertices.insert(id, p);
                        }
                    }
                }
            }
            TAG_ENTITIES_EDGES => {
                for (et, ep) in TlvIter::new(payload) {
                    if et != TAG_EDGE {
                        continue;
                    }
                    let mut eid = None;
                    let mut v0 = None;
                    let mut v1 = None;
                    for (ft, fp) in TlvIter::new(ep) {
                        match ft {
                            TAG_DRAWING_ELEM => eid = parse_drawing_element(fp).entity_id,
                            TAG_EDGE_START_VERT => v0 = read_var_id(fp),
                            TAG_EDGE_END_VERT => v1 = read_var_id(fp),
                            _ => {}
                        }
                    }
                    if let (Some(id), Some(a), Some(b)) = (eid, v0, v1) {
                        ent.edges.insert(id, (a, b));
                    }
                }
            }
            TAG_ENTITIES_FACES => {
                for (ft, fp) in TlvIter::new(payload) {
                    if ft != TAG_FACE {
                        continue;
                    }
                    let mut meta = DrawingElementMeta::default();
                    let mut plane_normal = DVec3::Z;
                    let mut back_mat_id = None;
                    let mut loops = Vec::new();
                    for (ct, cp) in TlvIter::new(fp) {
                        match ct {
                            TAG_DRAWING_ELEM => meta = parse_drawing_element(cp),
                            TAG_FACE_PLANE if cp.len() >= 24 => {
                                let n = DVec3::new(
                                    read_f64_le(cp, 0),
                                    read_f64_le(cp, 8),
                                    read_f64_le(cp, 16),
                                );
                                if n.is_finite() && n.length_squared() > 1e-12 {
                                    plane_normal = n.normalize();
                                }
                            }
                            TAG_FACE_BACK_MAT => back_mat_id = read_var_id(cp),
                            TAG_FACE_LOOPS => {
                                for (lt, lp) in TlvIter::new(cp) {
                                    if lt != TAG_LOOP {
                                        continue;
                                    }
                                    for (lut, lup) in TlvIter::new(lp) {
                                        if lut != TAG_LOOP_EDGE_USES {
                                            continue;
                                        }
                                        let mut edge_uses = Vec::new();
                                        for (eut, eup) in TlvIter::new(lup) {
                                            if eut != TAG_EDGE_USE {
                                                continue;
                                            }
                                            let mut edge_id = None;
                                            let mut rev = false;
                                            for (ut, up) in TlvIter::new(eup) {
                                                match ut {
                                                    TAG_EDGE_USE_EDGE_ID => {
                                                        edge_id = read_var_id(up)
                                                    }
                                                    TAG_EDGE_USE_REVERSED if !up.is_empty() => {
                                                        rev = up[0] != 0
                                                    }
                                                    _ => {}
                                                }
                                            }
                                            if let Some(eid) = edge_id {
                                                edge_uses.push((eid, rev));
                                            }
                                        }
                                        if edge_uses.len() >= 3 {
                                            loops.push(edge_uses);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if !loops.is_empty() {
                        ent.faces.push(SkpFace {
                            front_mat_id: meta.front_mat_id,
                            back_mat_id,
                            hidden: meta.hidden,
                            plane_normal,
                            loops,
                        });
                    }
                }
            }
            TAG_ENTITIES_INSTANCES => {
                for (it, ip) in TlvIter::new(payload) {
                    if it == TAG_COMP_INSTANCE {
                        if let Some(inst) = parse_instance_node(ip) {
                            ent.instances.push(inst);
                        }
                    }
                }
            }
            TAG_ENTITIES_GROUPS => {
                for (gt, gp) in TlvIter::new(payload) {
                    if gt != TAG_GROUP {
                        continue;
                    }
                    for (it, ip) in TlvIter::new(gp) {
                        if it == TAG_COMP_INSTANCE {
                            if let Some(inst) = parse_instance_node(ip) {
                                ent.instances.push(inst);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ent
}

fn parse_model_dat(
    model_dat: &[u8],
) -> Result<(SkpEntities, HashMap<u64, SkpComponentDef>, HashMap<u64, String>), String> {
    let mut root_payload = None;
    for (tag, payload) in TlvIter::new(model_dat) {
        if tag == TAG_MODEL_ROOT {
            root_payload = Some(payload);
            break;
        }
    }
    let root = root_payload.ok_or("Invalid SketchUp model.dat: missing root tag 500 (0x01F4)")?;

    let mut root_entities = SkpEntities::default();
    let mut definitions: HashMap<u64, SkpComponentDef> = HashMap::new();
    let mut mat_id_to_name: HashMap<u64, String> = HashMap::new();

    for (tag, payload) in TlvIter::new(root) {
        match tag {
            TAG_MODEL_MATERIALS => {
                for (t1, p1) in TlvIter::new(payload) {
                    if t1 != TAG_MAT_LIST {
                        continue;
                    }
                    for (t2, p2) in TlvIter::new(p1) {
                        if t2 != TAG_MAT_LIST_ITEMS {
                            continue;
                        }
                        for (mt, mp) in TlvIter::new(p2) {
                            if mt != TAG_MATERIAL {
                                continue;
                            }
                            let mut mid = None;
                            let mut mname = None;
                            for (ft, fp) in TlvIter::new(mp) {
                                match ft {
                                    TAG_ENTITY_BASE => mid = parse_entity_base_id(fp),
                                    TAG_MATERIAL_NAME => {
                                        mname = Some(String::from_utf8_lossy(fp).into_owned());
                                    }
                                    _ => {}
                                }
                            }
                            if let (Some(id), Some(name)) = (mid, mname) {
                                mat_id_to_name.insert(id, name);
                            }
                        }
                    }
                }
            }
            TAG_MODEL_ENTITIES => {
                for (et, ep) in TlvIter::new(payload) {
                    if et == TAG_ENTITIES {
                        root_entities = parse_entities_block(ep);
                    }
                }
            }
            TAG_MODEL_DEFINITIONS => {
                for (t1, p1) in TlvIter::new(payload) {
                    if t1 != TAG_DEF_LIST {
                        continue;
                    }
                    for (t2, p2) in TlvIter::new(p1) {
                        if t2 != TAG_DEF_LIST_ITEMS {
                            continue;
                        }
                        for (dt, dp) in TlvIter::new(p2) {
                            if dt != TAG_COMP_DEF {
                                continue;
                            }
                            let mut name = String::new();
                            let mut entities = None;
                            for (ft, fp) in TlvIter::new(dp) {
                                match ft {
                                    TAG_COMP_DEF_NAME => {
                                        name = String::from_utf8_lossy(fp).into_owned();
                                    }
                                    TAG_ENTITIES => {
                                        entities = Some(parse_entities_block(fp));
                                    }
                                    _ => {}
                                }
                            }
                            if let Some(ent) = entities {
                                if let Some(def_id) = ent.entity_id {
                                    definitions.insert(
                                        def_id,
                                        SkpComponentDef {
                                            name,
                                            entities: ent,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok((root_entities, definitions, mat_id_to_name))
}

// ═══════════════════════════════════════════════════════════════════════════
// 2D Polygon Triangulation with Inner Hole Bridging (Concave & Holed Faces)
// ═══════════════════════════════════════════════════════════════════════════

fn reconstruct_loop_positions(
    edge_uses: &[(u64, bool)],
    edges: &HashMap<u64, (u64, u64)>,
    vertices: &HashMap<u64, DVec3>,
) -> Vec<DVec3> {
    let mut pts = Vec::with_capacity(edge_uses.len());
    for &(eid, reversed) in edge_uses {
        let Some(&(v0, v1)) = edges.get(&eid) else {
            continue;
        };
        let vid = if reversed { v1 } else { v0 };
        if let Some(&p) = vertices.get(&vid) {
            // Skip duplicate consecutive vertices
            if pts
                .last()
                .map(|last: &DVec3| (*last - p).length_squared() < 1e-10)
                .unwrap_or(false)
            {
                continue;
            }
            pts.push(p);
        }
    }
    if pts.len() >= 2 && (*pts.first().unwrap() - *pts.last().unwrap()).length_squared() < 1e-10 {
        pts.pop();
    }
    pts
}

fn signed_area_2d(poly: &[DVec2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        a += p0.x * p1.y - p1.x * p0.y;
    }
    0.5 * a
}

#[inline]
fn cross_2d(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn point_in_triangle_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    let eps = -1e-9;
    c1 >= eps && c2 >= eps && c3 >= eps
}

/// Bridge a CW hole loop into a CCW outer loop by finding the rightmost hole vertex `M`
/// and a mutually-visible vertex on `outer` (David Eberly's ear-clipping hole bridging).
fn bridge_hole_into_outer(
    outer: &mut Vec<(DVec2, usize)>,
    hole: &[(DVec2, usize)],
) {
    if hole.len() < 3 || outer.len() < 3 {
        return;
    }
    // 1. Find rightmost vertex M of the hole
    let mut m_idx = 0usize;
    for i in 1..hole.len() {
        if hole[i].0.x > hole[m_idx].0.x
            || (hole[i].0.x == hole[m_idx].0.x && hole[i].0.y > hole[m_idx].0.y)
        {
            m_idx = i;
        }
    }
    let m_pt = hole[m_idx].0;

    // 2. Shoot +X horizontal ray from M to find closest intersecting edge on outer
    let mut best_x = f64::INFINITY;
    let mut best_edge_start = None;
    let mut hit_vertex_idx = None;
    let n = outer.len();
    for i in 0..n {
        let a = outer[i].0;
        let b = outer[(i + 1) % n].0;
        // Only consider edges crossing m_pt.y with interior to the left (a.y <= m.y <= b.y or vice versa)
        let crosses = (a.y <= m_pt.y && b.y >= m_pt.y) || (b.y <= m_pt.y && a.y >= m_pt.y);
        if !crosses {
            continue;
        }
        let dy = b.y - a.y;
        if dy.abs() < 1e-12 {
            // Horizontal edge at same Y
            if (a.y - m_pt.y).abs() < 1e-9 {
                for &(vx, vi) in &[(a.x, i), (b.x, (i + 1) % n)] {
                    if vx >= m_pt.x - 1e-9 && vx < best_x {
                        best_x = vx;
                        hit_vertex_idx = Some(vi);
                        best_edge_start = None;
                    }
                }
            }
            continue;
        }
        let t = (m_pt.y - a.y) / dy;
        let ix = a.x + t * (b.x - a.x);
        if ix >= m_pt.x - 1e-9 && ix < best_x {
            best_x = ix;
            if t.abs() < 1e-9 {
                hit_vertex_idx = Some(i);
                best_edge_start = None;
            } else if (t - 1.0).abs() < 1e-9 {
                hit_vertex_idx = Some((i + 1) % n);
                best_edge_start = None;
            } else {
                hit_vertex_idx = None;
                best_edge_start = Some(i);
            }
        }
    }

    let bridge_idx = if let Some(vi) = hit_vertex_idx {
        vi
    } else if let Some(ei) = best_edge_start {
        let a = outer[ei].0;
        let b = outer[(ei + 1) % n].0;
        let i_pt = DVec2::new(best_x, m_pt.y);
        let p_idx = if a.x >= b.x { ei } else { (ei + 1) % n };
        let p_pt = outer[p_idx].0;
        // Check if any reflex vertex lies inside triangle (M, I, P)
        let mut chosen = p_idx;
        let mut best_angle = f64::INFINITY;
        let mut best_dist_sq = f64::INFINITY;
        let tri_ccw = cross_2d(m_pt, i_pt, p_pt) >= 0.0;
        let (ta, tb, tc) = if tri_ccw {
            (m_pt, i_pt, p_pt)
        } else {
            (m_pt, p_pt, i_pt)
        };
        for r in 0..n {
            if r == p_idx {
                continue;
            }
            let rp = outer[r].0;
            if (rp - m_pt).length_squared() < 1e-12 {
                continue;
            }
            if point_in_triangle_2d(rp, ta, tb, tc) {
                let d = rp - m_pt;
                let angle = d.y.abs().atan2(d.x.max(1e-12));
                let dist_sq = d.length_squared();
                if angle < best_angle - 1e-9
                    || ((angle - best_angle).abs() <= 1e-9 && dist_sq < best_dist_sq)
                {
                    best_angle = angle;
                    best_dist_sq = dist_sq;
                    chosen = r;
                }
            }
        }
        chosen
    } else {
        // Fallback: closest outer vertex to M
        (0..n)
            .min_by(|&a, &b| {
                (outer[a].0 - m_pt)
                    .length_squared()
                    .total_cmp(&(outer[b].0 - m_pt).length_squared())
            })
            .unwrap_or(0)
    };

    // Splice hole into outer at bridge_idx:
    // ... outer[bridge_idx] -> hole[m_idx] -> hole[m_idx+1] ... -> hole[m_idx] -> outer[bridge_idx] ...
    let mut spliced = Vec::with_capacity(outer.len() + hole.len() + 2);
    spliced.extend_from_slice(&outer[..=bridge_idx]);
    for k in 0..=hole.len() {
        spliced.push(hole[(m_idx + k) % hole.len()]);
    }
    spliced.push(outer[bridge_idx]);
    spliced.extend_from_slice(&outer[bridge_idx + 1..]);
    *outer = spliced;
}

/// Robust 2D ear-clipping triangulator for a simple CCW polygon (indices refer to `all_pts`).
fn ear_clip_ccw(poly: &[(DVec2, usize)]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[poly[0].1, poly[1].1, poly[2].1]];
    }

    let mut ring: Vec<(DVec2, usize)> = poly.to_vec();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n + 16;

    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;

        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];

            // Skip zero-length duplicate bridge corners
            if (prev.0 - curr.0).length_squared() < 1e-12
                || (curr.0 - next.0).length_squared() < 1e-12
            {
                ring.remove(i);
                clipped = true;
                break;
            }

            let cross = cross_2d(prev.0, curr.0, next.0);
            if cross <= 1e-11 {
                continue; // Reflex or collinear vertex
            }

            let mut any_inside = false;
            for j in 0..m {
                if j == (i + m - 1) % m || j == i || j == (i + 1) % m {
                    continue;
                }
                let p = ring[j].0;
                // Bridge vertices share identical coordinates with one of the triangle corners
                if (p - prev.0).length_squared() < 1e-11
                    || (p - curr.0).length_squared() < 1e-11
                    || (p - next.0).length_squared() < 1e-11
                {
                    continue;
                }
                if point_in_triangle_2d(p, prev.0, curr.0, next.0) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push([prev.1, curr.1, next.1]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Relaxed pass: clip the convex/near-collinear vertex with smallest non-negative cross
            let mut best = None;
            let mut best_abs = f64::INFINITY;
            for i in 0..m {
                let prev = ring[(i + m - 1) % m].0;
                let curr = ring[i].0;
                let next = ring[(i + 1) % m].0;
                let c = cross_2d(prev, curr, next);
                if c >= -1e-7 && c.abs() < best_abs {
                    best_abs = c.abs();
                    best = Some(i);
                }
            }
            let drop_i = best.unwrap_or(0);
            let prev = ring[(drop_i + m - 1) % m];
            let curr = ring[drop_i];
            let next = ring[(drop_i + 1) % m];
            if cross_2d(prev.0, curr.0, next.0).abs() > 1e-11 {
                tris.push([prev.1, curr.1, next.1]);
            }
            ring.remove(drop_i);
        }
    }

    if ring.len() == 3 {
        let c = cross_2d(ring[0].0, ring[1].0, ring[2].0);
        if c.abs() > 1e-11 {
            tris.push([ring[0].1, ring[1].1, ring[2].1]);
        }
    }
    tris
}

/// Triangulate a 3D planar face with 1 outer loop + 0..N inner hole loops.
/// Returns `(all_3d_points, triangle_indices, plane_u_axis, plane_v_axis, face_normal)`.
fn triangulate_skp_face(
    loops_3d: &[Vec<DVec3>],
    hint_normal: DVec3,
) -> Option<(Vec<DVec3>, Vec<[usize; 3]>, DVec3, DVec3, DVec3)> {
    if loops_3d.is_empty() {
        return None;
    }

    // Compute robust face normal (prefer SketchUp plane normal, fallback to Newell method on loop 0).
    let mut normal = hint_normal;
    if !normal.is_finite() || normal.length_squared() < 1e-10 {
        let lp = &loops_3d[0];
        let mut n = DVec3::ZERO;
        for i in 0..lp.len() {
            let a = lp[i];
            let b = lp[(i + 1) % lp.len()];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
        }
        if n.length_squared() < 1e-12 {
            return None;
        }
        normal = n.normalize();
    } else {
        normal = normal.normalize();
    }

    // Build orthonormal 2D plane basis `(u_axis, v_axis)` aligned cleanly with world X/Y for UVs.
    let ref_up = if normal.z.abs() < 0.99 {
        DVec3::Z
    } else {
        DVec3::Y
    };
    let u_axis = ref_up.cross(normal).normalize_or_zero();
    let u_axis = if u_axis.length_squared() > 1e-8 {
        u_axis
    } else {
        DVec3::X
    };
    let v_axis = normal.cross(u_axis).normalize();

    let origin = loops_3d[0][0];
    let mut all_pts: Vec<DVec3> = Vec::new();
    let mut proj_loops: Vec<(f64, Vec<(DVec2, usize)>)> = Vec::with_capacity(loops_3d.len());

    for lp in loops_3d {
        if lp.len() < 3 {
            continue;
        }
        let mut ring = Vec::with_capacity(lp.len());
        let mut pts2 = Vec::with_capacity(lp.len());
        for &p in lp {
            let idx = all_pts.len();
            all_pts.push(p);
            let d = p - origin;
            let p2 = DVec2::new(d.dot(u_axis), d.dot(v_axis));
            ring.push((p2, idx));
            pts2.push(p2);
        }
        let area = signed_area_2d(&pts2);
        if area.abs() > 1e-10 {
            proj_loops.push((area, ring));
        }
    }
    if proj_loops.is_empty() {
        return None;
    }

    // Largest absolute area loop is the outer boundary; remaining loops are holes.
    let outer_idx = (0..proj_loops.len())
        .max_by(|&a, &b| proj_loops[a].0.abs().total_cmp(&proj_loops[b].0.abs()))
        .unwrap_or(0);
    let (outer_area, mut outer) = proj_loops.remove(outer_idx);
    if outer_area < 0.0 {
        outer.reverse();
    }

    // Orient holes CW (negative signed area) and sort by max-X descending so bridging never crosses unbridged holes.
    let mut holes: Vec<(f64, Vec<(DVec2, usize)>)> = Vec::with_capacity(proj_loops.len());
    for (area, mut h) in proj_loops {
        if area > 0.0 {
            h.reverse();
        }
        let max_x = h
            .iter()
            .map(|(p, _)| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        holes.push((max_x, h));
    }
    holes.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, hole) in holes {
        bridge_hole_into_outer(&mut outer, &hole);
    }

    let tris = ear_clip_ccw(&outer);
    if tris.is_empty() {
        return None;
    }
    Some((all_pts, tris, u_axis, v_axis, normal))
}

// ═══════════════════════════════════════════════════════════════════════════
// Recursive Scene Expansion -> SplaX `MeshPrimitive` -> `WorldBuffer`
// ═══════════════════════════════════════════════════════════════════════════

#[inline]
fn skp_inches_zup_to_splax_meters_yup(p: DVec3) -> Vec3 {
    Vec3::new(
        (p.x * INCHES_TO_METERS) as f32,
        (p.z * INCHES_TO_METERS) as f32,
        (-p.y * INCHES_TO_METERS) as f32,
    )
}

#[inline]
fn skp_normal_zup_to_splax_yup(n: DVec3) -> Vec3 {
    Vec3::new(n.x as f32, n.z as f32, -n.y as f32).normalize_or_zero()
}

struct ExpandCtx<'a> {
    definitions: &'a HashMap<u64, SkpComponentDef>,
    mat_id_to_name: &'a HashMap<u64, String>,
    materials_by_name: &'a HashMap<String, SkpMaterialDef>,
    default_mat: SkpMaterialDef,
    coord: crate::codecs::CoordSystem,
    material_outline_groups: bool,
    buckets: BTreeMap<(String, String), MeshPrimitive>,
    bucket_mat_names: BTreeMap<(String, String), String>,
    tri_count: usize,
    truncated: bool,
}

impl<'a> ExpandCtx<'a> {
    fn resolve_material(&self, mat_id: Option<u64>) -> (String, &SkpMaterialDef) {
        if let Some(id) = mat_id {
            if let Some(name) = self.mat_id_to_name.get(&id) {
                if let Some(def) = self.materials_by_name.get(name) {
                    return (name.clone(), def);
                }
                return (name.clone(), &self.default_mat);
            }
        }
        (String::new(), &self.default_mat)
    }

    fn expand_entities(
        &mut self,
        ent: &SkpEntities,
        world_xf: DMat4,
        inherited_mat: Option<u64>,
        group_label: &str,
        depth: usize,
        visiting_defs: &mut HashSet<u64>,
    ) {
        if depth > MAX_INSTANCE_DEPTH || self.truncated {
            return;
        }
        let lin3 = DMat3::from_mat4(world_xf);
        let det = lin3.determinant();
        if !det.is_finite() || det.abs() < 1e-18 {
            return;
        }
        let mirrored = det < 0.0;
        let normal_xf = lin3.inverse().transpose();

        for face in &ent.faces {
            if face.hidden {
                continue;
            }
            if self.tri_count >= MAX_SKP_TRIANGLES {
                self.truncated = true;
                return;
            }
            let loops_3d: Vec<Vec<DVec3>> = face
                .loops
                .iter()
                .map(|eu| reconstruct_loop_positions(eu, &ent.edges, &ent.vertices))
                .filter(|lp| lp.len() >= 3)
                .collect();
            let Some((pts_local, tris, u_axis, v_axis, face_n_local)) =
                triangulate_skp_face(&loops_3d, face.plane_normal)
            else {
                continue;
            };

            let eff_mat_id = face.front_mat_id.or(face.back_mat_id).or(inherited_mat);
            let (mat_name, mat_def_ref) = self.resolve_material(eff_mat_id);
            let mat_def = mat_def_ref.clone();
            let key = (
                mat_name.clone(),
                if self.material_outline_groups {
                    group_label.to_string()
                } else {
                    String::new()
                },
            );

            self.bucket_mat_names
                .entry(key.clone())
                .or_insert_with(|| mat_name.clone());
            let tex_scale = mat_def.tex_scale_in;
            let has_tex = mat_def.texture.is_some();

            let bucket = self.buckets.entry(key).or_insert_with(|| MeshPrimitive {
                base_color: mat_def.rgba_linear,
                emissive_factor: [0.0, 0.0, 0.0],
                metallic_factor: 0.0,
                roughness_factor: 0.72,
                double_sided: true,
                alpha_mode: mat_def.alpha_mode,
                alpha_cutoff: 0.5,
                texture: mat_def.texture.clone(),
                ..MeshPrimitive::default()
            });

            let wn_skp = (normal_xf * face_n_local).normalize_or_zero();
            let mut wn = convert_pos(skp_normal_zup_to_splax_yup(wn_skp), self.coord);
            if wn.length_squared() < 1e-4 {
                wn = Vec3::Y;
            }

            let base_v = bucket.positions.len() as u32;
            for &lp in &pts_local {
                let wp_skp = world_xf.transform_point3(lp);
                let wp = convert_pos(skp_inches_zup_to_splax_meters(wp_skp), self.coord);
                bucket.positions.push(wp);
                bucket.normals.push(wn);
                if has_tex {
                    let u = (lp.dot(u_axis) / tex_scale[0]) as f32;
                    let v = (-lp.dot(v_axis) / tex_scale[1]) as f32;
                    bucket.uvs.push(Vec2::new(u, v));
                }
            }

            for tri in tris {
                if self.tri_count >= MAX_SKP_TRIANGLES {
                    self.truncated = true;
                    break;
                }
                let (i0, i1, i2) = if mirrored {
                    (
                        base_v + tri[0] as u32,
                        base_v + tri[2] as u32,
                        base_v + tri[1] as u32,
                    )
                } else {
                    (
                        base_v + tri[0] as u32,
                        base_v + tri[1] as u32,
                        base_v + tri[2] as u32,
                    )
                };
                bucket.indices.push(i0);
                bucket.indices.push(i1);
                bucket.indices.push(i2);
                self.tri_count += 1;
            }
        }

        // Recursively expand ComponentInstances and Groups
        for inst in &ent.instances {
            if inst.hidden || self.truncated {
                continue;
            }
            if visiting_defs.contains(&inst.def_id) {
                continue;
            }
            let Some(def) = self.definitions.get(&inst.def_id) else {
                continue;
            };
            visiting_defs.insert(inst.def_id);
            let child_xf = world_xf * inst.transform;
            let child_mat = inst.mat_id.or(inherited_mat);
            let child_group = if !def.name.is_empty() {
                def.name.as_str()
            } else {
                group_label
            };
            self.expand_entities(
                &def.entities,
                child_xf,
                child_mat,
                child_group,
                depth + 1,
                visiting_defs,
            );
            visiting_defs.remove(&inst.def_id);
        }
    }
}

#[inline]
fn skp_inches_zup_to_splax_meters(p: DVec3) -> Vec3 {
    skp_inches_zup_to_splax_meters_yup(p)
}

/// Decode a SketchUp 2021+ (`.skp`) file buffer into a SplaX `WorldBuffer` of surface splats.
pub fn decode_skp(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let name_str = name.into();
    let pk_off = locate_skp_zip_offset(bytes)?;
    let zip = MiniZip::open(&bytes[pk_off..])?;
    let s_opts = opts.sanitized();

    let model_dat = zip
        .read_entry("model.dat")
        .ok_or("SketchUp .skp ZIP archive is missing 'model.dat'")??;

    let materials_by_name = load_zip_materials(&zip, s_opts.max_texture_dim);
    let (root_entities, definitions, mat_id_to_name) = parse_model_dat(&model_dat)?;

    let coord = s_opts
        .coord_system
        .resolve_for(crate::codecs::AssetFormat::Skp);

    let mut ctx = ExpandCtx {
        definitions: &definitions,
        mat_id_to_name: &mat_id_to_name,
        materials_by_name: &materials_by_name,
        default_mat: SkpMaterialDef::default(),
        coord,
        material_outline_groups: s_opts.material_outline_groups,
        buckets: BTreeMap::new(),
        bucket_mat_names: BTreeMap::new(),
        tri_count: 0,
        truncated: false,
    };

    let mut visiting = HashSet::new();
    ctx.expand_entities(&root_entities, DMat4::IDENTITY, None, "root", 0, &mut visiting);

    if ctx.buckets.is_empty() || ctx.tri_count == 0 {
        return Err(format!(
            "SketchUp .skp '{}' contained 0 visible triangulatable faces",
            name_str
        ));
    }

    // Build deterministic per-material `MaterialGpu` table and assign `material_slot`.
    let footprint = if s_opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let mut materials_gpu: Vec<MaterialGpu> = vec![MaterialGpu::default()];
    let mut primitives: Vec<MeshPrimitive> = Vec::with_capacity(ctx.buckets.len());

    for (idx, (key, mut prim)) in ctx.buckets.into_iter().enumerate() {
        if prim.indices.len() < 3 {
            continue;
        }
        let mname = ctx.bucket_mat_names.get(&key).cloned().unwrap_or_default();
        let outline_id = if s_opts.material_outline_groups {
            ((idx % 250) + 1) as u16
        } else {
            1
        };
        if materials_gpu.len() < 2046 {
            let slot_idx = materials_gpu.len() as u16;
            let mdef = materials_by_name
                .get(&mname)
                .cloned()
                .unwrap_or_default();
            materials_gpu.push(MaterialGpu::from_params(
                [255, 255, 255],
                mdef.rgba_linear[3],
                0.0,
                0.72,
                0.5,
                1.0,
                [0.0, 0.0, 0.0],
                0.0,
                1,
                0.0,
                0.1,
                [255, 180, 140],
                0.5,
                footprint,
                0,
                outline_id,
                0,
                false,
                false,
                false,
            ));
            prim.material_slot = slot_idx;
        }
        primitives.push(prim);
    }

    let mut wb = bake_mesh_primitives_to_splats(name_str, &primitives, &s_opts)?;
    if materials_gpu.len() > 1 {
        wb.materials = materials_gpu;
    }
    if ctx.truncated {
        wb.import_warnings.push(format!(
            "SketchUp .skp exceeded {MAX_SKP_TRIANGLES} triangles; geometry was safely truncated."
        ));
    }
    Ok(wb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tlv(tag: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(6 + payload.len());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn var_id_bytes(id: u64) -> Vec<u8> {
        let b = id.to_le_bytes();
        let mut len = 8;
        while len > 1 && b[len - 1] == 0 {
            len -= 1;
        }
        b[..len].to_vec()
    }

    fn make_entity_base(id: u64) -> Vec<u8> {
        tlv(TAG_ENTITY_BASE, &tlv(TAG_ENTITY_ID, &var_id_bytes(id)))
    }

    fn make_drawing_elem(id: u64, mat_id: Option<u64>, hidden: bool) -> Vec<u8> {
        let mut p = make_entity_base(id);
        if let Some(m) = mat_id {
            p.extend_from_slice(&tlv(TAG_DRAWING_FRONT_MAT, &var_id_bytes(m)));
        }
        p.extend_from_slice(&tlv(TAG_DRAWING_FLAGS, &[if hidden { 0x07 } else { 0x06 }]));
        tlv(TAG_DRAWING_ELEM, &p)
    }

    fn build_uncompressed_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let local_off = out.len() as u32;
            let nb = name.as_bytes();
            // Local file header
            out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // crc unused by MiniZip
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            // Central directory record
            cd.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn skp_triangulate_concave_polygon_with_hole() {
        // 4x4 outer square in XY plane with a 1x1 inner square hole
        let outer = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(4.0, 0.0, 0.0),
            DVec3::new(4.0, 4.0, 0.0),
            DVec3::new(0.0, 4.0, 0.0),
        ];
        let hole = vec![
            DVec3::new(1.5, 1.5, 0.0),
            DVec3::new(2.5, 1.5, 0.0),
            DVec3::new(2.5, 2.5, 0.0),
            DVec3::new(1.5, 2.5, 0.0),
        ];
        let (pts, tris, _, _, _) =
            triangulate_skp_face(&[outer, hole], DVec3::Z).expect("triangulate holed quad");
        assert_eq!(tris.len(), 8, "square with square hole yields 8 triangles");
        let total_area: f64 = tris
            .iter()
            .map(|t| 0.5 * (pts[t[1]] - pts[t[0]]).cross(pts[t[2]] - pts[t[0]]).length())
            .sum();
        assert!(
            (total_area - 15.0).abs() < 1e-6,
            "expected area 16 - 1 = 15, got {total_area}"
        );
    }

    #[test]
    fn skp_decode_synthetic_vff_zip_with_instanced_quad_and_material() {
        // Build a 100" x 100" square (2.54m x 2.54m) inside a ComponentDefinition, placed at Z = +100"
        let verts = [
            (10u64, [0.0f64, 0.0, 0.0]),
            (11u64, [100.0, 0.0, 0.0]),
            (12u64, [100.0, 100.0, 0.0]),
            (13u64, [0.0, 100.0, 0.0]),
        ];
        let mut v_bytes = Vec::new();
        for (id, p) in verts {
            let mut vp = make_entity_base(id);
            let mut pos_b = Vec::new();
            for c in p {
                pos_b.extend_from_slice(&c.to_le_bytes());
            }
            vp.extend_from_slice(&tlv(TAG_VERTEX_POS, &pos_b));
            v_bytes.extend_from_slice(&tlv(TAG_VERTEX, &vp));
        }

        let edges = [(20u64, 10, 11), (21, 11, 12), (22, 12, 13), (23, 13, 10)];
        let mut e_bytes = Vec::new();
        for (id, a, b) in edges {
            let mut ep = make_drawing_elem(id, None, false);
            ep.extend_from_slice(&tlv(TAG_EDGE_START_VERT, &var_id_bytes(a)));
            ep.extend_from_slice(&tlv(TAG_EDGE_END_VERT, &var_id_bytes(b)));
            e_bytes.extend_from_slice(&tlv(TAG_EDGE, &ep));
        }

        let mut eus = Vec::new();
        for &(eid, _, _) in &edges {
            let mut eup = tlv(TAG_EDGE_USE_EDGE_ID, &var_id_bytes(eid));
            eup.extend_from_slice(&tlv(TAG_EDGE_USE_REVERSED, &[0]));
            eus.extend_from_slice(&tlv(TAG_EDGE_USE, &eup));
        }
        let loop_b = tlv(TAG_LOOP, &tlv(TAG_LOOP_EDGE_USES, &eus));
        let mut face_p = make_drawing_elem(30, Some(900), false);
        let mut plane_b = Vec::new();
        for c in [0.0f64, 0.0, 1.0, 0.0] {
            plane_b.extend_from_slice(&c.to_le_bytes());
        }
        face_p.extend_from_slice(&tlv(TAG_FACE_PLANE, &plane_b));
        face_p.extend_from_slice(&tlv(TAG_FACE_LOOPS, &loop_b));
        let f_bytes = tlv(TAG_FACE, &face_p);

        let mut def_ent = make_drawing_elem(500, None, false);
        def_ent.extend_from_slice(&tlv(TAG_ENTITIES_VERTICES, &v_bytes));
        def_ent.extend_from_slice(&tlv(TAG_ENTITIES_EDGES, &e_bytes));
        def_ent.extend_from_slice(&tlv(TAG_ENTITIES_FACES, &f_bytes));

        let mut def_node = tlv(TAG_ENTITIES, &def_ent);
        def_node.extend_from_slice(&tlv(TAG_COMP_DEF_NAME, b"TestSlab"));
        let sec_defs = tlv(
            TAG_MODEL_DEFINITIONS,
            &tlv(TAG_DEF_LIST, &tlv(TAG_DEF_LIST_ITEMS, &tlv(TAG_COMP_DEF, &def_node))),
        );

        // Root instance translating slab to Z = +100" (Y = +2.54m in SplaX)
        let mut inst_p = make_drawing_elem(600, None, false);
        let mat13 = [
            1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 100.0, 1.0,
        ];
        let mut xf_b = Vec::new();
        for v in mat13 {
            xf_b.extend_from_slice(&v.to_le_bytes());
        }
        inst_p.extend_from_slice(&tlv(TAG_COMP_INST_TRANSFORM, &xf_b));
        inst_p.extend_from_slice(&tlv(TAG_COMP_INST_DEF_ID, &var_id_bytes(500)));
        let mut root_ent = make_drawing_elem(1, None, false);
        root_ent.extend_from_slice(&tlv(TAG_ENTITIES_INSTANCES, &tlv(TAG_COMP_INSTANCE, &inst_p)));
        let sec_ent = tlv(TAG_MODEL_ENTITIES, &tlv(TAG_ENTITIES, &root_ent));

        // Material 900 -> "WhiteboxBlue"
        let mut mat_p = make_entity_base(900);
        mat_p.extend_from_slice(&tlv(TAG_MATERIAL_NAME, b"WhiteboxBlue"));
        let sec_mat = tlv(
            TAG_MODEL_MATERIALS,
            &tlv(TAG_MAT_LIST, &tlv(TAG_MAT_LIST_ITEMS, &tlv(TAG_MATERIAL, &mat_p))),
        );

        let mut root_inner = Vec::new();
        root_inner.extend_from_slice(&sec_mat);
        root_inner.extend_from_slice(&sec_defs);
        root_inner.extend_from_slice(&sec_ent);
        let model_dat = tlv(TAG_MODEL_ROOT, &root_inner);

        let mat_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<materialDocument><mat:material name="WhiteboxBlue" colorRed="64" colorGreen="160" colorBlue="240" trans="1" useTrans="0" hasTexture="0" /></materialDocument>"#;
        let zip_bytes = build_uncompressed_zip(&[
            ("model.dat", &model_dat),
            ("materials/WhiteboxBlue/material.xml", mat_xml),
        ]);

        // Prepend SketchUp 2022 VFF header
        let mut skp = vec![0xFF, 0xFE, 0xFF, 14];
        for ch in "SketchUp Model".encode_utf16() {
            skp.extend_from_slice(&ch.to_le_bytes());
        }
        skp.extend_from_slice(&[0xFF, 0xFE, 0xFF, 10]);
        for ch in "{22.0.316}".encode_utf16() {
            skp.extend_from_slice(&ch.to_le_bytes());
        }
        skp.extend_from_slice(b"VFF\x08\x00\x01\x00");
        skp.extend_from_slice(&zip_bytes);

        assert_eq!(inspect_skp_version(&skp).as_deref(), Some("22.0.316"));

        let opts = AssetImportOptions {
            max_splats: 4000,
            ..Default::default()
        };
        let wb = decode_skp("synthetic.skp", &skp, &opts).expect("decode synthetic .skp");
        assert!(!wb.splats.is_empty());
        // Check Y-up conversion: SketchUp Z=100" -> SplaX Y≈2.54m; SketchUp Y=[0..100"] -> SplaX Z=[-2.54..0]
        assert!(
            (wb.bounds_min.y - 2.54).abs() < 0.08 && (wb.bounds_max.y - 2.54).abs() < 0.08,
            "expected Y around 2.54m, got {:?}",
            (wb.bounds_min, wb.bounds_max)
        );
        assert!(
            wb.bounds_max.x > 2.4 && wb.bounds_min.z < -2.4,
            "expected X in [0,2.54], Z in [-2.54,0], got {:?}",
            (wb.bounds_min, wb.bounds_max)
        );
    }

    #[test]
    fn skp_transform_6502_is_row_major_linear_plus_translation() {
        // +90 deg Z rotation around square [0..100]^2 with tx=100 maps (x, y) -> (100 - y, x)
        let doubles: [f64; 13] = [
            0.0, -1.0, 0.0, // row 0
            1.0, 0.0, 0.0, // row 1
            0.0, 0.0, 1.0, // row 2
            100.0, 0.0, 5.0, // translation
            1.0, // w
        ];
        let mut payload = Vec::with_capacity(104);
        for d in doubles {
            payload.extend_from_slice(&d.to_le_bytes());
        }
        let mat = parse_skp_transform(&payload);
        let p = mat.transform_point3(DVec3::new(20.0, 80.0, 3.0));
        assert!((p.x - 20.0).abs() < 1e-9, "expected x=20, got {}", p.x);
        assert!((p.y - 20.0).abs() < 1e-9, "expected y=20, got {}", p.y);
        assert!((p.z - 8.0).abs() < 1e-9, "expected z=8, got {}", p.z);
    }

    #[test]
    fn skp_decode_project_whitebox_if_present() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("whiteboxes")
            .join("体素元素测试关卡.skp");
        if !p.is_file() {
            return;
        }
        let bytes = std::fs::read(&p).expect("read staged whitebox .skp");
        assert_eq!(inspect_skp_version(&bytes).as_deref(), Some("22.0.316"));
        let thumb = extract_skp_thumbnail_png(&bytes).expect("extract embedded SKP thumbnail PNG");
        assert!(thumb.len() > 1000);
        let opts = AssetImportOptions {
            max_splats: 120_000,
            pivot_mode: crate::codecs::PivotMode::BottomCenter,
            ..Default::default()
        };
        let (wb, fmt) = crate::codecs::import_splats_from_path(&p, &opts)
            .expect("decode real SketchUp whitebox .skp");
        assert_eq!(fmt, crate::codecs::AssetFormat::Skp);
        assert!(wb.splats.len() > 10_000, "got {} splats", wb.splats.len());
        assert!(wb.materials.len() > 5, "got {} materials", wb.materials.len());
        let extent = wb.bounds_max - wb.bounds_min;
        println!(
            "[SKP Real Whitebox] splats={}, materials={}, bounds_min={:?}, bounds_max={:?}, extent={:?}",
            wb.splats.len(),
            wb.materials.len(),
            wb.bounds_min,
            wb.bounds_max,
            extent
        );
        assert!(extent.x > 10.0 && extent.y > 2.0 && extent.z > 10.0);
        assert!(wb.bounds_min.y.abs() < 0.25, "BottomCenter should ground min.y near 0");
    }
}
