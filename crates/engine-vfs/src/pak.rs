use crate::sha256::sha256_hex;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

pub const CLAWPAK_MAGIC: &[u8; 8] = b"CLAWPAK1";
pub const CLAWPAK_MAX_ENTRY_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClawPakEntry {
    /// Canonical relative `res://` path without scheme (e.g. `"scenes/main.ron"`).
    pub path: String,
    pub offset: u64,
    pub compressed_len: u64,
    pub raw_len: u64,
    pub compressed: bool,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClawPakIndex {
    pub version: u32,
    pub entries: Vec<ClawPakEntry>,
}

/// Summary returned when packing a project directory into a single `.clawpak` archive.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClawPakReport {
    pub out_path: String,
    pub file_count: usize,
    pub raw_bytes: u64,
    pub packed_bytes: u64,
}

/// Binary archive format for shipping closed-source CodeClaw games:
/// `[8B MAGIC "CLAWPAK1"][8B index_offset u64 LE][8B index_len u64 LE][...payload blobs...][JSON ClawPakIndex]`
pub struct ClawPakArchive {
    data: Vec<u8>,
    entries: BTreeMap<String, ClawPakEntry>,
}

impl ClawPakArchive {
    pub fn open_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("Failed to read .clawpak '{}': {e}", path.display()))?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 24 || &data[0..8] != CLAWPAK_MAGIC {
            return Err("Invalid .clawpak header magic (expected CLAWPAK1)".to_string());
        }
        let idx_offset = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let idx_len = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        let idx_end = idx_offset
            .checked_add(idx_len)
            .ok_or_else(|| "Corrupt .clawpak index offset overflow".to_string())?;
        if idx_offset < 24 || idx_end > data.len() {
            return Err("Corrupt .clawpak index bounds".to_string());
        }
        let index: ClawPakIndex = serde_json::from_slice(&data[idx_offset..idx_end])
            .map_err(|e| format!("Corrupt .clawpak JSON index: {e}"))?;
        let mut entries = BTreeMap::new();
        for entry in index.entries {
            let norm = normalize_rel_path(&entry.path)?;
            entries.insert(norm, entry);
        }
        Ok(Self { data, entries })
    }

    pub fn exists(&self, rel_path: &str) -> bool {
        normalize_rel_path(rel_path)
            .ok()
            .map(|p| self.entries.contains_key(&p))
            .unwrap_or(false)
    }

    pub fn list_prefix(&self, rel_dir: &str) -> Vec<String> {
        let Ok(prefix) = normalize_rel_path(rel_dir) else {
            return Vec::new();
        };
        let prefix_slash = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}/")
        };
        self.entries
            .keys()
            .filter(|k| prefix_slash.is_empty() || k.starts_with(&prefix_slash))
            .cloned()
            .collect()
    }

    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>, String> {
        let norm = normalize_rel_path(rel_path)?;
        let entry = self
            .entries
            .get(&norm)
            .ok_or_else(|| format!("Asset 'res://{norm}' not found in .clawpak"))?;
        if entry.raw_len as usize > CLAWPAK_MAX_ENTRY_BYTES {
            return Err(format!(
                "Asset 'res://{norm}' exceeds max entry size ({} bytes)",
                entry.raw_len
            ));
        }
        let start = entry.offset as usize;
        let len = entry.compressed_len as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| "Corrupt .clawpak entry range".to_string())?;
        if end > self.data.len() {
            return Err(format!("Corrupt .clawpak entry bounds for 'res://{norm}'"));
        }
        let slice = &self.data[start..end];
        let raw = if entry.compressed {
            let mut dec = ZlibDecoder::new(slice);
            let mut out = Vec::with_capacity(entry.raw_len as usize);
            dec.read_to_end(&mut out)
                .map_err(|e| format!("Failed to decompress 'res://{norm}': {e}"))?;
            out
        } else {
            slice.to_vec()
        };
        if raw.len() as u64 != entry.raw_len {
            return Err(format!(
                "Integrity error for 'res://{norm}': length mismatch ({} vs {})",
                raw.len(),
                entry.raw_len
            ));
        }
        let actual_sha = sha256_hex(&raw);
        if actual_sha != entry.sha256 {
            return Err(format!(
                "SHA-256 mismatch for 'res://{norm}': expected {}, got {actual_sha}",
                entry.sha256
            ));
        }
        Ok(raw)
    }
}

/// Pack a game project directory into a deterministic, integrity-checked `.clawpak` archive.
pub fn pack_directory_to_clawpak(src_dir: &Path, out_pak: &Path) -> Result<ClawPakReport, String> {
    if !src_dir.is_dir() {
        return Err(format!(
            "Project directory '{}' does not exist",
            src_dir.display()
        ));
    }
    let mut rel_files = Vec::new();
    collect_files_recursive(src_dir, src_dir, &mut rel_files)?;
    rel_files.sort();

    let mut payload = Vec::new();
    // Reserve 24-byte header
    payload.extend_from_slice(CLAWPAK_MAGIC);
    payload.extend_from_slice(&[0u8; 16]);

    let mut entries = Vec::with_capacity(rel_files.len());
    let mut raw_total = 0u64;

    for rel in rel_files {
        let full = src_dir.join(&rel);
        let raw = std::fs::read(&full)
            .map_err(|e| format!("Failed to read '{}': {e}", full.display()))?;
        raw_total = raw_total.saturating_add(raw.len() as u64);
        let digest = sha256_hex(&raw);

        // Try zlib compression; store uncompressed if already compressed (e.g. PNG/SPZ/OGG)
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw)
            .map_err(|e| format!("Compression failed for '{rel}': {e}"))?;
        let compressed_bytes = enc
            .finish()
            .map_err(|e| format!("Compression finish failed for '{rel}': {e}"))?;
        let use_compressed = compressed_bytes.len() + 16 < raw.len();
        let stored = if use_compressed {
            &compressed_bytes
        } else {
            &raw
        };

        let offset = payload.len() as u64;
        payload.extend_from_slice(stored);
        entries.push(ClawPakEntry {
            path: rel,
            offset,
            compressed_len: stored.len() as u64,
            raw_len: raw.len() as u64,
            compressed: use_compressed,
            sha256: digest,
        });
    }

    let index = ClawPakIndex {
        version: 1,
        entries,
    };
    let idx_bytes = serde_json::to_vec(&index)
        .map_err(|e| format!("Failed to serialize .clawpak index: {e}"))?;
    let idx_offset = payload.len() as u64;
    let idx_len = idx_bytes.len() as u64;
    payload.extend_from_slice(&idx_bytes);

    payload[8..16].copy_from_slice(&idx_offset.to_le_bytes());
    payload[16..24].copy_from_slice(&idx_len.to_le_bytes());

    if let Some(parent) = out_pak.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(out_pak, &payload)
        .map_err(|e| format!("Failed to write .clawpak '{}': {e}", out_pak.display()))?;

    Ok(ClawPakReport {
        out_path: out_pak.display().to_string(),
        file_count: index.entries.len(),
        raw_bytes: raw_total,
        packed_bytes: payload.len() as u64,
    })
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<String>,
) -> Result<(), String> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to scan directory '{}': {e}", dir.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("Directory entry error: {e}"))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        // Skip hidden VCS/editor/build dirs & existing `.clawpak` outputs
        if name.starts_with('.')
            || name.eq_ignore_ascii_case("dist")
            || name.eq_ignore_ascii_case("target")
            || name.ends_with(".clawpak")
        {
            continue;
        }
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| format!("Metadata error for '{}': {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_recursive(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|_| "Failed to strip project root".to_string())?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_str);
        }
    }
    Ok(())
}

/// Strictly validate and normalize a relative `res://` or `user://` path (rejecting `..`, drive prefixes, NUL).
pub fn normalize_rel_path(raw: &str) -> Result<String, String> {
    let stripped = raw
        .trim()
        .strip_prefix("res://")
        .or_else(|| raw.trim().strip_prefix("user://"))
        .or_else(|| raw.trim().strip_prefix("builtin://"))
        .unwrap_or(raw.trim());
    if stripped.contains('\0') {
        return Err("Path cannot contain NUL byte".to_string());
    }
    let replaced = stripped.replace('\\', "/");
    if replaced.starts_with('/') || replaced.contains(':') {
        return Err(format!("Absolute or drive-prefixed path rejected: '{raw}'"));
    }
    let mut parts = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(format!("Path traversal '..' rejected: '{raw}'"));
        }
        parts.push(seg);
    }
    Ok(parts.join("/"))
}
