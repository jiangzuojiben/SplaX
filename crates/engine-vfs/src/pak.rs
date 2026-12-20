use crate::export::{ShippingOverrides, glob_matches};
use crate::manifest::{PROJECT_MANIFEST_FILENAME, ProjectManifest};
use crate::sha256::sha256_hex;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const CHUNKS_MANIFEST_FILENAME: &str = "chunks.manifest.json";

pub const SPLAXPAK_MAGIC: &[u8; 8] = b"SPLXPAK1";
pub const SPLAXPAK_MAGIC_V2: &[u8; 8] = b"SPLXPAK2";
/// Optional trailer appended after an embedded `.splaxpak` inside a single-file native executable:
/// `[...exe...][...splaxpak...][8B pak_len u64 LE][8B "SPLXTRL1"]`.
pub const SPLAXPAK_TRAILER_MAGIC: &[u8; 8] = b"SPLXTRL1";
pub const SPLAXPAK_MAX_ENTRY_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplaxPakEntry {
    /// Canonical relative `res://` path without scheme (e.g. `"scenes/main.ron"`).
    pub path: String,
    pub offset: u64,
    pub compressed_len: u64,
    pub raw_len: u64,
    pub compressed: bool,
    pub sha256: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SplaxPakMetadata {
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub shipping: bool,
    #[serde(default)]
    pub app_version: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplaxPakIndex {
    pub version: u32,
    #[serde(default)]
    pub metadata: SplaxPakMetadata,
    pub entries: Vec<SplaxPakEntry>,
}

/// Multi-pak chunk manifest written alongside `game.splaxpak` when `ChunkStrategy::ByScene` is active.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkManifest {
    pub schema_version: u32,
    pub base_file: String,
    pub base_sha256: String,
    pub base_bytes: u64,
    pub chunks: Vec<ChunkManifestEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkManifestEntry {
    pub name: String,
    pub entry_scene: String,
    /// Relative path next to `game.splaxpak` (e.g. `"chunks/chunk_level2.splaxpak"`).
    pub file: String,
    pub sha256: String,
    pub packed_bytes: u64,
    pub file_count: usize,
    #[serde(default)]
    pub preload: bool,
    #[serde(default)]
    pub files: Vec<String>,
}

/// Returns true for already-compressed asset formats where running Zlib wastes CPU with near-zero gain.
pub fn is_precompressed_extension(rel: &str) -> bool {
    let ext = Path::new(rel)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    matches!(
        ext.as_deref(),
        Some(
            "png"
                | "jpg"
                | "jpeg"
                | "webp"
                | "ogg"
                | "mp3"
                | "flac"
                | "aac"
                | "m4a"
                | "mp4"
                | "webm"
                | "spz"
                | "spxg2"
                | "spxv"
                | "woff2"
                | "zip"
                | "gz"
                | "dds"
                | "exr"
                | "hdr"
        )
    )
}

/// Cooking & filtering options for `.splaxpak` v2 packaging (`splax build`).
#[derive(Clone, Debug)]
pub struct SplaxPakCookOptions {
    /// Optional explicit list of normalized relative paths to pack (used by dependency-graph tree-shaking
    /// and multi-pak chunking). When `Some`, directory scanning is bypassed and only these files
    /// (plus any virtual keys in `cooked_overrides`) are included.
    pub explicit_files: Option<Vec<String>>,
    /// Optional in-memory cooked byte overrides keyed by normalized relative `res://` path
    /// (used for L2 texture downscaling, auto-baked `.spz`/rewritten scenes without mutating disk).
    pub cooked_overrides: BTreeMap<String, Vec<u8>>,
    /// Optional include globs (empty = include all non-excluded files; ignored when `explicit_files` is `Some`).
    pub include_globs: Vec<String>,
    /// Exclude globs applied to relative `res://` paths.
    pub exclude_globs: Vec<String>,
    /// Optional shipping overrides stamped into the packed `splax.project.ron` copy.
    pub shipping_overrides: Option<ShippingOverrides>,
    /// Strip `//` & `/* ... */` comments and empty lines from `.ron` text assets during cooking.
    pub strip_ron_comments: bool,
    /// Reuse identical SHA-256 payload blobs inside `.splaxpak` (zero format break).
    pub deduplicate_blobs: bool,
    /// Zlib compression level (1 = fast, 6 = balanced, 9 = best).
    pub compression_level: u32,
    /// Optional content-hashed incremental cook cache directory (e.g. `.splax/cook_cache/<target>`).
    pub cache_dir: Option<PathBuf>,
    /// Target label recorded into `.splaxpak` v2 metadata (e.g. `"web"`, `"windows"`).
    pub target_label: Option<String>,
    /// Game version string recorded into metadata.
    pub app_version: Option<String>,
    /// Format version (`1` for legacy `SPLXPAK1`, `2` for cooked `SPLXPAK2`).
    pub format_version: u32,
}

impl Default for SplaxPakCookOptions {
    fn default() -> Self {
        Self {
            explicit_files: None,
            cooked_overrides: BTreeMap::new(),
            include_globs: Vec::new(),
            exclude_globs: Vec::new(),
            shipping_overrides: None,
            strip_ron_comments: false,
            deduplicate_blobs: true,
            compression_level: 9,
            cache_dir: None,
            target_label: None,
            app_version: None,
            format_version: 2,
        }
    }
}

/// Summary returned when packing a project directory into a single `.splaxpak` archive.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplaxPakReport {
    pub out_path: String,
    pub format_version: u32,
    pub file_count: usize,
    pub excluded_count: usize,
    pub raw_bytes: u64,
    pub packed_bytes: u64,
    pub pak_sha256: String,
    #[serde(default)]
    pub dedup_count: usize,
    #[serde(default)]
    pub dedup_saved_bytes: u64,
    #[serde(default)]
    pub cache_hits: usize,
    #[serde(default)]
    pub cache_misses: usize,
    #[serde(default)]
    pub precompressed_bypassed: usize,
    #[serde(default)]
    pub size_by_extension: BTreeMap<String, u64>,
    #[serde(default)]
    pub size_by_top_dir: BTreeMap<String, u64>,
    #[serde(default)]
    pub top_files: Vec<(String, u64)>,
}

/// Binary archive format for shipping closed-source SplaX games:
/// `[8B MAGIC "SPLXPAK1"|"SPLXPAK2"][8B index_offset u64 LE][8B index_len u64 LE][...payload blobs...][JSON SplaxPakIndex]`
pub struct SplaxPakArchive {
    data: Vec<u8>,
    entries: BTreeMap<String, SplaxPakEntry>,
    format_version: u32,
    metadata: SplaxPakMetadata,
}

impl SplaxPakArchive {
    pub fn open_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("Failed to read .splaxpak '{}': {e}", path.display()))?;
        Self::from_bytes(data)
    }

    /// Attempt to extract an embedded `.splaxpak` appended to the end of a standalone executable.
    pub fn open_from_exe_trailer(exe_path: &Path) -> Result<Option<Self>, String> {
        let data = std::fs::read(exe_path)
            .map_err(|e| format!("Failed to read executable '{}': {e}", exe_path.display()))?;
        if data.len() < 40 {
            return Ok(None);
        }
        let trailer_start = data.len() - 16;
        if &data[trailer_start + 8..] != SPLAXPAK_TRAILER_MAGIC {
            return Ok(None);
        }
        let pak_len =
            u64::from_le_bytes(data[trailer_start..trailer_start + 8].try_into().unwrap()) as usize;
        if pak_len < 24 || pak_len > trailer_start {
            return Err("Corrupt embedded .splaxpak trailer length".to_string());
        }
        let pak_slice = data[trailer_start - pak_len..trailer_start].to_vec();
        Ok(Some(Self::from_bytes(pak_slice)?))
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 24 {
            return Err("Invalid .splaxpak header (file too small)".to_string());
        }
        let magic = &data[0..8];
        let format_version = if magic == SPLAXPAK_MAGIC {
            1
        } else if magic == SPLAXPAK_MAGIC_V2 {
            2
        } else {
            return Err("Invalid .splaxpak header magic (expected SPLXPAK1 or SPLXPAK2)".to_string());
        };
        let idx_offset = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let idx_len = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        let idx_end = idx_offset
            .checked_add(idx_len)
            .ok_or_else(|| "Corrupt .splaxpak index offset overflow".to_string())?;
        if idx_offset < 24 || idx_end > data.len() {
            return Err("Corrupt .splaxpak index bounds".to_string());
        }
        let index: SplaxPakIndex = serde_json::from_slice(&data[idx_offset..idx_end])
            .map_err(|e| format!("Corrupt .splaxpak JSON index: {e}"))?;
        let mut entries = BTreeMap::new();
        for entry in index.entries {
            let norm = normalize_rel_path(&entry.path)?;
            entries.insert(norm, entry);
        }
        Ok(Self {
            data,
            entries,
            format_version: index.version.max(format_version),
            metadata: index.metadata,
        })
    }

    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    pub fn metadata(&self) -> &SplaxPakMetadata {
        &self.metadata
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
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
            .ok_or_else(|| format!("Asset 'res://{norm}' not found in .splaxpak"))?;
        if entry.raw_len as usize > SPLAXPAK_MAX_ENTRY_BYTES {
            return Err(format!(
                "Asset 'res://{norm}' exceeds max entry size ({} bytes)",
                entry.raw_len
            ));
        }
        let start = entry.offset as usize;
        let len = entry.compressed_len as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| "Corrupt .splaxpak entry range".to_string())?;
        if end > self.data.len() {
            return Err(format!("Corrupt .splaxpak entry bounds for 'res://{norm}'"));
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

/// Pack a game project directory into a deterministic, integrity-checked `.splaxpak` archive (default options).
pub fn pack_directory_to_splaxpak(src_dir: &Path, out_pak: &Path) -> Result<SplaxPakReport, String> {
    let mut opts = SplaxPakCookOptions::default();
    opts.format_version = 1;
    pack_directory_with_options(src_dir, out_pak, &opts)
}

/// Pack and cook a game project directory into a `.splaxpak` archive with glob filtering,
/// shipping manifest rewriting, RON comment stripping, and detailed size breakdown telemetry.
pub fn pack_directory_with_options(
    src_dir: &Path,
    out_pak: &Path,
    opts: &SplaxPakCookOptions,
) -> Result<SplaxPakReport, String> {
    if !src_dir.is_dir() {
        return Err(format!(
            "Project directory '{}' does not exist",
            src_dir.display()
        ));
    }
    let mut rel_files: Vec<String> = Vec::new();
    let mut excluded_count = 0usize;
    if let Some(ref explicit) = opts.explicit_files {
        let mut set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for rel in explicit {
            if let Ok(norm) = normalize_rel_path(rel) {
                if !norm.is_empty() {
                    set.insert(norm);
                }
            }
        }
        rel_files.extend(set);
    } else {
        let mut all_files = Vec::new();
        collect_files_recursive(src_dir, src_dir, &mut all_files)?;
        all_files.sort();

        for rel in all_files {
            // Always retain `splax.project.ron` so shipping runtimes can boot
            let is_manifest = rel.eq_ignore_ascii_case(PROJECT_MANIFEST_FILENAME);
            if !is_manifest {
                if !opts.include_globs.is_empty()
                    && !opts.include_globs.iter().any(|g| glob_matches(g, &rel))
                {
                    excluded_count += 1;
                    continue;
                }
                if opts.exclude_globs.iter().any(|g| glob_matches(g, &rel)) {
                    excluded_count += 1;
                    continue;
                }
            }
            rel_files.push(rel);
        }
    }

    let format_version = if opts.format_version >= 2 { 2 } else { 1 };
    let magic = if format_version >= 2 {
        SPLAXPAK_MAGIC_V2
    } else {
        SPLAXPAK_MAGIC
    };

    if let Some(ref cdir) = opts.cache_dir {
        let _ = std::fs::create_dir_all(cdir);
    }
    let comp_level = opts.compression_level.clamp(1, 9);

    let mut payload = Vec::new();
    payload.extend_from_slice(magic);
    payload.extend_from_slice(&[0u8; 16]);

    let mut entries = Vec::with_capacity(rel_files.len());
    let mut raw_total = 0u64;
    let mut dedup_count = 0usize;
    let mut dedup_saved_bytes = 0u64;
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;
    let mut precompressed_bypassed = 0usize;
    let mut seen_blobs: HashMap<String, (u64, u64, bool)> = HashMap::new();
    let mut size_by_extension: BTreeMap<String, u64> = BTreeMap::new();
    let mut size_by_top_dir: BTreeMap<String, u64> = BTreeMap::new();
    let mut per_file_sizes: Vec<(String, u64)> = Vec::with_capacity(rel_files.len());

    for rel in rel_files {
        let mut raw = if let Some(override_bytes) = opts.cooked_overrides.get(&rel) {
            override_bytes.clone()
        } else {
            let full = src_dir.join(&rel);
            std::fs::read(&full)
                .map_err(|e| format!("Failed to read '{}': {e}", full.display()))?
        };

        // Cook `splax.project.ron` with shipping overrides without modifying disk sources
        if rel.eq_ignore_ascii_case(PROJECT_MANIFEST_FILENAME) {
            if let Some(overrides) = &opts.shipping_overrides {
                if let Ok(txt) = String::from_utf8(raw.clone()) {
                    if let Ok(mut manifest) =
                        ProjectManifest::from_str_auto(&txt, Path::new(PROJECT_MANIFEST_FILENAME))
                    {
                        manifest.shipping.ipc_enabled = overrides.ipc_enabled;
                        manifest.shipping.hot_reload = overrides.hot_reload;
                        manifest.debug.allow_cheats_in_shipping = overrides.allow_cheats;
                        if let Some(ltf) = overrides.log_to_file {
                            manifest.debug.log_to_file = ltf;
                        }
                        let cooked = manifest.to_ron_string()?;
                        raw = cooked.into_bytes();
                    }
                }
            }
        } else if opts.strip_ron_comments && rel.to_ascii_lowercase().ends_with(".ron") {
            if let Ok(txt) = String::from_utf8(raw.clone()) {
                let stripped = strip_ron_comments_safe(&txt);
                raw = stripped.into_bytes();
            }
        }

        raw_total = raw_total.saturating_add(raw.len() as u64);
        let digest = sha256_hex(&raw);

        // 1. Content-addressed payload deduplication (zero format break!)
        if opts.deduplicate_blobs {
            if let Some(&(dup_offset, dup_len, dup_compressed)) = seen_blobs.get(&digest) {
                dedup_count += 1;
                dedup_saved_bytes = dedup_saved_bytes.saturating_add(dup_len);
                per_file_sizes.push((rel.clone(), 0));
                entries.push(SplaxPakEntry {
                    path: rel,
                    offset: dup_offset,
                    compressed_len: dup_len,
                    raw_len: raw.len() as u64,
                    compressed: dup_compressed,
                    sha256: digest,
                });
                continue;
            }
        }

        // 2. Smart pre-compressed bypass + content-hashed incremental cook cache
        let (use_compressed, stored_vec): (bool, Vec<u8>) = if is_precompressed_extension(&rel) {
            precompressed_bypassed += 1;
            (false, raw.clone())
        } else {
            let cache_file = opts
                .cache_dir
                .as_ref()
                .map(|cdir| cdir.join(format!("{digest}_L{comp_level}.blob")));
            let cached = cache_file
                .as_ref()
                .and_then(|p| std::fs::read(p).ok())
                .filter(|b| !b.is_empty());
            if let Some(blob) = cached {
                cache_hits += 1;
                (blob[0] == 1, blob[1..].to_vec())
            } else {
                cache_misses += 1;
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(comp_level));
                enc.write_all(&raw)
                    .map_err(|e| format!("Compression failed for '{rel}': {e}"))?;
                let compressed_bytes = enc
                    .finish()
                    .map_err(|e| format!("Compression finish failed for '{rel}': {e}"))?;
                let use_c = compressed_bytes.len() + 16 < raw.len();
                let chosen = if use_c { compressed_bytes } else { raw.clone() };
                if let Some(ref cpath) = cache_file {
                    let mut blob = Vec::with_capacity(1 + chosen.len());
                    blob.push(if use_c { 1 } else { 0 });
                    blob.extend_from_slice(&chosen);
                    let _ = std::fs::write(cpath, &blob);
                }
                (use_c, chosen)
            }
        };
        let stored = stored_vec.as_slice();

        let ext = Path::new(&rel)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| format!(".{}", s.to_ascii_lowercase()))
            .unwrap_or_else(|| "(no_ext)".to_string());
        *size_by_extension.entry(ext).or_insert(0) += stored.len() as u64;

        let top_dir = rel
            .split('/')
            .next()
            .filter(|_| rel.contains('/'))
            .unwrap_or("(root)")
            .to_string();
        *size_by_top_dir.entry(top_dir).or_insert(0) += stored.len() as u64;
        per_file_sizes.push((rel.clone(), stored.len() as u64));

        let offset = payload.len() as u64;
        payload.extend_from_slice(stored);
        if opts.deduplicate_blobs {
            seen_blobs.insert(digest.clone(), (offset, stored.len() as u64, use_compressed));
        }
        entries.push(SplaxPakEntry {
            path: rel,
            offset,
            compressed_len: stored.len() as u64,
            raw_len: raw.len() as u64,
            compressed: use_compressed,
            sha256: digest,
        });
    }

    per_file_sizes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    per_file_sizes.truncate(20);

    let index = SplaxPakIndex {
        version: format_version,
        metadata: SplaxPakMetadata {
            target: opts.target_label.clone(),
            shipping: opts.shipping_overrides.is_some(),
            app_version: opts.app_version.clone(),
        },
        entries,
    };
    let idx_bytes = serde_json::to_vec(&index)
        .map_err(|e| format!("Failed to serialize .splaxpak index: {e}"))?;
    let idx_offset = payload.len() as u64;
    let idx_len = idx_bytes.len() as u64;
    payload.extend_from_slice(&idx_bytes);

    payload[8..16].copy_from_slice(&idx_offset.to_le_bytes());
    payload[16..24].copy_from_slice(&idx_len.to_le_bytes());

    let pak_sha256 = sha256_hex(&payload);

    if let Some(parent) = out_pak.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(out_pak, &payload)
        .map_err(|e| format!("Failed to write .splaxpak '{}': {e}", out_pak.display()))?;

    Ok(SplaxPakReport {
        out_path: out_pak.display().to_string(),
        format_version,
        file_count: index.entries.len(),
        excluded_count,
        raw_bytes: raw_total,
        packed_bytes: payload.len() as u64,
        pak_sha256,
        dedup_count,
        dedup_saved_bytes,
        cache_hits,
        cache_misses,
        precompressed_bypassed,
        size_by_extension,
        size_by_top_dir,
        top_files: per_file_sizes,
    })
}

/// Append a `.splaxpak` file onto a copy of a standalone executable using `SPLXTRL1` trailer format.
pub fn embed_splaxpak_into_executable(
    template_exe: &Path,
    pak_path: &Path,
    out_exe: &Path,
) -> Result<u64, String> {
    let mut exe_bytes = std::fs::read(template_exe)
        .map_err(|e| format!("Failed to read template exe '{}': {e}", template_exe.display()))?;
    let pak_bytes = std::fs::read(pak_path)
        .map_err(|e| format!("Failed to read .splaxpak '{}': {e}", pak_path.display()))?;
    let pak_len = pak_bytes.len() as u64;
    exe_bytes.extend_from_slice(&pak_bytes);
    exe_bytes.extend_from_slice(&pak_len.to_le_bytes());
    exe_bytes.extend_from_slice(SPLAXPAK_TRAILER_MAGIC);
    if let Some(parent) = out_exe.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(out_exe, &exe_bytes)
        .map_err(|e| format!("Failed to write embedded executable '{}': {e}", out_exe.display()))?;
    Ok(exe_bytes.len() as u64)
}

/// String-literal-aware RON comment stripper (`//` and `/* ... */`) for smaller cooked assets.
fn strip_ron_comments_safe(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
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
        // Skip hidden VCS/editor/build dirs & existing `.splaxpak` outputs
        if name.starts_with('.')
            || name.eq_ignore_ascii_case("dist")
            || name.eq_ignore_ascii_case("target")
            || name.ends_with(".splaxpak")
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
