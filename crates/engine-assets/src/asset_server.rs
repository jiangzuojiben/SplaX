use crate::codecs::AssetImportOptions;
use crate::loader::load_asset_from_path_with_options;
use engine_core::render_settings::AssetId;
use engine_splat::types::{
    ImportedAnimClip, ImportedSkeleton, MaterialGpu, SplatGpu, SplatPbrData, SplatShData,
    WorldBuffer, compute_bounds, pack_kind_footprint_mat, unpack_kind_footprint,
};
use engine_volume::{VolumeAsset, VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
use glam::Vec3;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Immutable local-space Gaussian Splat asset owned by `AssetServer`.
/// Can originate either from an external file (`.glb`, `.gltf`, `.obj`, `.vox`, `.spz`,
/// `.compressed.ply`, `.ply`, `.splat`, `.bin`) or a cached procedural generator.
#[derive(Clone, Debug)]
pub struct SplatAsset {
    pub id: AssetId,
    pub name: String,
    pub source_uri: Option<String>,
    pub splats: Vec<SplatGpu>,
    /// Optional per-asset PBR material table (indexed by per-splat `local_mat_slot`).
    pub materials: Vec<MaterialGpu>,
    /// Optional per-splat 4-bone skinning weights imported from glTF/GLB (`JOINTS_0`/`WEIGHTS_0`).
    pub skin_weights: Vec<([u16; 4], [f32; 4])>,
    /// Optional imported skeleton hierarchy (glTF 2.0 `skins[]`).
    pub skeleton: Option<ImportedSkeleton>,
    /// Optional imported skeletal animation clips (glTF 2.0 `animations[]`).
    pub animations: Vec<ImportedAnimClip>,
    /// Non-fatal diagnostic warnings captured during import.
    pub import_warnings: Vec<String>,
    /// Optional per-splat sidecar metadata (e.g. TerrainTrail reaction codes cached per chunk).
    pub extra_meta: Vec<u8>,
    /// Optional sideband quantized SH1-3 view-dependent color coefficients.
    pub sh: SplatShData,
    /// P0: Optional sideband continuous per-splat `(roughness, metallic, ao)` overrides.
    pub pbr: SplatPbrData,
    /// P0: When true, `splats[*].anim_extra[3]` low 24 bits store 12+12-bit octahedral normals.
    pub oct12_normals: bool,
    /// P1: Optional GStex per-splat local UV derivatives & PBR texture layers.
    pub gstex: engine_splat::types::SplatGstexData,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub content_hash: u64,
    pub is_procedural: bool,
}

impl SplatAsset {
    pub fn center(&self) -> Vec3 {
        (self.bounds_min + self.bounds_max) * 0.5
    }

    pub fn radius(&self) -> f32 {
        ((self.bounds_max - self.bounds_min).length() * 0.5).max(0.25)
    }
}

/// Pluggable byte-source abstraction (implemented by `VirtualFileSystem` in `engine-runtime`)
/// so `AssetServer` and external codecs read packed `.splaxpak` resources without depending on `engine-vfs`.
pub trait AssetByteSource: Send + Sync {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String>;
    fn exists(&self, uri: &str) -> bool;
}

/// Normalize a relative or `res://` path cleanly using forward slashes.
pub fn parent_uri(uri: &str) -> Option<String> {
    let norm = uri.trim().replace('\\', "/");
    let (prefix, rest) = if let Some(r) = norm.strip_prefix("res://") {
        ("res://", r)
    } else if let Some(r) = norm.strip_prefix("RES://") {
        ("res://", r)
    } else {
        ("", norm.as_str())
    };
    let idx = rest.rfind('/')?;
    if idx == 0 {
        if prefix.is_empty() {
            Some("/".to_string())
        } else {
            Some(prefix.to_string())
        }
    } else {
        Some(format!("{prefix}{}", &rest[..idx]))
    }
}

/// Join a base URI (e.g. `res://assets/props`) with a relative asset reference (`textures/albedo.png`).
pub fn join_uri(base_uri: Option<&str>, rel: &str) -> String {
    let rel_clean = rel.trim().replace('\\', "/");
    if rel_clean.starts_with("res://") || rel_clean.starts_with("RES://") {
        return rel_clean;
    }
    let Some(base) = base_uri else {
        return rel_clean;
    };
    let base_trimmed = base.trim_end_matches('/');
    if base_trimmed == "res:/" || base_trimmed == "res://" {
        return format!("res://{}", rel_clean.trim_start_matches('/'));
    }
    let joined = format!("{base_trimmed}/{}", rel_clean.trim_start_matches("./"));
    // Collapse simple `..` segments inside relative/res paths
    let (prefix, body) = if let Some(r) = joined.strip_prefix("res://") {
        ("res://", r)
    } else {
        ("", joined.as_str())
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in body.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let _ = parts.pop();
            }
            other => parts.push(other),
        }
    }
    format!("{prefix}{}", parts.join("/"))
}

/// Central asset cache & loader for SplaX Engine.
/// Deduplicates external files by `(path URI, import options hash)` and procedural bakes by
/// content hash so moving/rotating/hiding entities or reloading identical assets incurs ZERO CPU re-baking.
#[derive(Default)]
pub struct AssetServer {
    assets: HashMap<AssetId, SplatAsset>,
    uri_index: HashMap<String, AssetId>,
    uri_opts_index: HashMap<(String, u64), AssetId>,
    proc_hash_index: HashMap<u64, AssetId>,
    base_dir: Option<PathBuf>,
    byte_source: Option<Arc<dyn AssetByteSource>>,
    /// Deduplicated per-URI load/0-splat failure diagnostics for verifier, state-graph & logging.
    load_errors: HashMap<String, String>,
    volume_uri_cache: HashMap<String, Arc<VolumeAsset>>,
    volume_preset_cache: HashMap<(VolumePresetKind, u32), Arc<VolumeAsset>>,
    /// Cache of hydrated external destructible voxel assets keyed by `(normalized_uri, max_dim, preserve_palette)`.
    destruct_voxel_cache: HashMap<(String, u32, bool), (u64, engine_destruct::ResolvedVoxelAsset)>,
    next_id: u64,
    bake_count: u64,
    file_load_count: u64,
}

impl AssetServer {
    pub fn new() -> Self {
        Self {
            assets: HashMap::new(),
            uri_index: HashMap::new(),
            uri_opts_index: HashMap::new(),
            proc_hash_index: HashMap::new(),
            base_dir: None,
            byte_source: None,
            load_errors: HashMap::new(),
            volume_uri_cache: HashMap::new(),
            volume_preset_cache: HashMap::new(),
            destruct_voxel_cache: HashMap::new(),
            next_id: 1,
            bake_count: 0,
            file_load_count: 0,
        }
    }

    /// Set the active project root directory so asset URIs resolve `res://` and project-relative
    /// paths cleanly without persisting machine-local absolute paths.
    pub fn set_base_dir(&mut self, dir: Option<PathBuf>) {
        self.load_errors.clear();
        self.base_dir = dir;
    }

    /// Inject a VFS-backed `AssetByteSource` so shipped `.splaxpak` and WebGPU archives resolve
    /// external 3D/Splat/Volume/Texture/WGSL URIs directly from memory without disk access.
    pub fn set_byte_source(&mut self, src: Option<Arc<dyn AssetByteSource>>) {
        self.load_errors.clear();
        self.byte_source = src;
    }

    pub fn byte_source(&self) -> Option<&Arc<dyn AssetByteSource>> {
        self.byte_source.as_ref()
    }

    pub fn base_dir(&self) -> Option<&Path> {
        self.base_dir.as_deref()
    }

    /// Return a clone of `(base_dir, byte_source)` so temporary/worker `AssetServer` instances
    /// inherit the same project VFS root.
    pub fn clone_source_config(&self) -> (Option<PathBuf>, Option<Arc<dyn AssetByteSource>>) {
        (self.base_dir.clone(), self.byte_source.clone())
    }

    /// Record a load or 0-splat error for `uri`. Returns `true` if this error is new or changed
    /// (useful for deduplicated one-shot stderr logging).
    pub fn record_load_error(&mut self, uri: &str, err: String) -> bool {
        let key = uri.trim().to_string();
        if self.load_errors.get(&key).map(|s| s.as_str()) == Some(err.as_str()) {
            return false;
        }
        self.load_errors.insert(key, err);
        true
    }

    /// Retrieve the most recent load failure message recorded for `uri`, if any.
    pub fn last_load_error(&self, uri: &str) -> Option<&str> {
        self.load_errors.get(uri.trim()).map(|s| s.as_str())
    }

    /// Clear any cached load error for `uri` (called after a successful non-empty load).
    pub fn clear_load_error(&mut self, uri: &str) {
        self.load_errors.remove(uri.trim());
    }

    /// Resolve a `res://...` or relative URI against `base_dir` to a filesystem path.
    pub fn resolve_uri_path(&self, uri: &str) -> PathBuf {
        let trimmed = uri.trim();
        let stripped = trimmed
            .strip_prefix("res://")
            .or_else(|| trimmed.strip_prefix("RES://"))
            .map(|s| s.trim_start_matches('/'));
        if let Some(rel) = stripped {
            if let Some(ref root) = self.base_dir {
                return root.join(rel);
            }
            return PathBuf::from(rel);
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            return p.to_path_buf();
        }
        if let Some(ref root) = self.base_dir {
            let candidate = root.join(p);
            if candidate.exists() {
                return candidate;
            }
        }
        p.to_path_buf()
    }

    /// Read raw file bytes using VFS-first order (`byte_source` -> `resolve_uri_path` on disk).
    pub fn read_raw_uri_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        let trimmed = uri.trim();
        if let Some(src) = self.byte_source.as_ref() {
            if src.exists(trimmed) {
                return src.read_bytes(trimmed);
            }
            let norm = trimmed.replace('\\', "/");
            if norm != trimmed && src.exists(&norm) {
                return src.read_bytes(&norm);
            }
            if !norm.starts_with("res://") && !Path::new(trimmed).is_absolute() {
                let res_uri = format!("res://{}", norm.trim_start_matches("./").trim_start_matches('/'));
                if src.exists(&res_uri) {
                    return src.read_bytes(&res_uri);
                }
            }
        }
        let resolved = self.resolve_uri_path(trimmed);
        std::fs::read(&resolved).map_err(|e| format!("Failed to read URI '{trimmed}' ({}): {e}", resolved.display()))
    }

    /// Convert a filesystem path to a portable project-relative `res://...` URI when inside `base_dir`.
    pub fn path_to_project_uri(&self, path: &Path) -> String {
        if let Some(ref root) = self.base_dir {
            let norm_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
            let norm_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if let Ok(rel) = norm_path.strip_prefix(&norm_root) {
                let rel_s = rel.to_string_lossy().replace('\\', "/");
                return format!("res://{}", rel_s.trim_start_matches('/'));
            }
        }
        path.to_string_lossy().replace('\\', "/")
    }

    /// Resolve and cache an external `.vox` asset for `VoxelRecipe::AssetRef`, automatically
    /// refreshing when the underlying bytes change.
    pub fn resolve_voxel_asset(
        &mut self,
        uri: &str,
        max_dim: u32,
        preserve_palette: bool,
    ) -> Result<engine_destruct::ResolvedVoxelAsset, String> {
        let trimmed = uri.trim();
        if trimmed.is_empty() {
            return Err("Empty voxel asset URI".to_string());
        }
        let bytes = self.read_raw_uri_bytes(trimmed)?;
        let content_hash = crate::codecs::vox_codec::hash_vox_bytes(&bytes);
        let cap_dim = max_dim.clamp(1, engine_destruct::MAX_VOLUME_DIM);
        let key = (trimmed.replace('\\', "/"), cap_dim, preserve_palette);
        if let Some((cached_hash, cached_asset)) = self.destruct_voxel_cache.get(&key)
            && *cached_hash == content_hash
        {
            return Ok(cached_asset.clone());
        }
        let base_volume = crate::codecs::vox_codec::decode_vox_to_volume(
            &bytes,
            engine_destruct::DEFAULT_VOXEL_SIZE,
            cap_dim,
            preserve_palette,
        )?;
        let resolved = engine_destruct::ResolvedVoxelAsset {
            uri: trimmed.to_string(),
            asset_hash: content_hash,
            base_volume,
        };
        self.destruct_voxel_cache
            .insert(key, (content_hash, resolved.clone()));
        self.clear_load_error(trimmed);
        Ok(resolved)
    }

    /// Hydrate a `DestructibleVoxelComp` if it references an external `VoxelRecipe::AssetRef`.
    /// Returns `Ok(true)` if the component's resolved asset was loaded or updated.
    pub fn hydrate_destructible_comp(
        &mut self,
        dv: &mut engine_destruct::DestructibleVoxelComp,
    ) -> Result<bool, String> {
        let Some((uri, max_dim, preserve_palette)) = dv.external_asset_spec() else {
            return Ok(false);
        };
        let uri_owned = uri.to_string();
        let prev_hash = dv
            .resolved_asset
            .as_ref()
            .filter(|a| a.uri == uri_owned)
            .map(|a| a.asset_hash);
        match self.resolve_voxel_asset(&uri_owned, max_dim, preserve_palette) {
            Ok(resolved) => {
                let updated = prev_hash != Some(resolved.asset_hash);
                dv.set_resolved_asset(resolved);
                Ok(updated)
            }
            Err(err) => {
                self.record_load_error(&uri_owned, err.clone());
                Err(err)
            }
        }
    }

    /// Clear cached external destructible voxel assets (all or matching `uri`).
    pub fn invalidate_voxel_asset_cache(&mut self, uri: Option<&str>) {
        if let Some(target) = uri {
            let norm = target.trim().replace('\\', "/");
            self.destruct_voxel_cache.retain(|(k, _, _), _| k != &norm);
        } else {
            self.destruct_voxel_cache.clear();
        }
    }

    fn alloc_id(&mut self) -> AssetId {
        let id = AssetId(self.next_id.max(1));
        self.next_id = id.0.saturating_add(1);
        id
    }

    pub fn get(&self, id: AssetId) -> Option<&SplatAsset> {
        self.assets.get(&id)
    }

    pub fn get_procedural_id(&self, content_hash: u64) -> Option<AssetId> {
        self.proc_hash_index.get(&content_hash).copied()
    }

    pub fn get_by_uri(&self, uri: &str) -> Option<&SplatAsset> {
        if let Some(&id) = self.uri_index.get(uri) {
            return self.assets.get(&id);
        }
        let norm = normalize_uri(Path::new(uri));
        self.uri_index
            .get(&norm)
            .and_then(|&id| self.assets.get(&id))
    }

    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Monotonic counter of actual procedural CPU bakes performed (used to assert zero-rebake invariants).
    pub fn bake_count(&self) -> u64 {
        self.bake_count
    }

    pub fn file_load_count(&self) -> u64 {
        self.file_load_count
    }

    /// Insert a raw local-space `SplatAsset` directly (e.g. unit tests or synthetic assets).
    pub fn insert_raw(
        &mut self,
        name: impl Into<String>,
        source_uri: Option<String>,
        splats: Vec<SplatGpu>,
    ) -> AssetId {
        let id = self.alloc_id();
        let (bounds_min, bounds_max) = compute_bounds(&splats);
        if let Some(ref uri) = source_uri {
            let def_hash = AssetImportOptions::default().cache_hash();
            self.uri_index.insert(uri.clone(), id);
            self.uri_opts_index.insert((uri.clone(), def_hash), id);
        }
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: name.into(),
                source_uri,
                splats,
                materials: Vec::new(),
                skin_weights: Vec::new(),
                skeleton: None,
                animations: Vec::new(),
                import_warnings: Vec::new(),
                extra_meta: Vec::new(),
                sh: SplatShData::default(),
                pbr: SplatPbrData::default(),
                oct12_normals: false,
                gstex: engine_splat::types::SplatGstexData::default(),
                bounds_min,
                bounds_max,
                content_hash: id.0,
                is_procedural: false,
            },
        );
        id
    }

    /// Insert a decoded `WorldBuffer` (preserving materials, skin weights, and SH1-3 sideband data).
    pub fn insert_world_buffer(
        &mut self,
        wb: WorldBuffer,
        source_uri: Option<String>,
    ) -> AssetId {
        let id = self.alloc_id();
        let (bounds_min, bounds_max) = compute_bounds(&wb.splats);
        if let Some(ref uri) = source_uri {
            let def_hash = AssetImportOptions::default().cache_hash();
            self.uri_index.insert(uri.clone(), id);
            self.uri_opts_index.insert((uri.clone(), def_hash), id);
        }
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: wb.name,
                source_uri,
                splats: wb.splats,
                materials: wb.materials,
                skin_weights: wb.skin_weights,
                skeleton: wb.skeleton,
                animations: wb.animations,
                import_warnings: wb.import_warnings,
                extra_meta: Vec::new(),
                sh: wb.sh,
                pbr: wb.pbr,
                oct12_normals: wb.oct12_normals,
                gstex: wb.gstex,
                bounds_min,
                bounds_max,
                content_hash: id.0,
                is_procedural: false,
            },
        );
        id
    }

    /// Load an external 3D / 3DGS asset file into local-space `AssetServer` cache using default options.
    pub fn load_file(&mut self, path: &Path) -> Result<AssetId, String> {
        self.load_file_with_options(path, &AssetImportOptions::default())
    }

    /// Load an external 3D / 3DGS asset file with custom import options (deduplicated by `(URI, opts.cache_hash())`).
    pub fn load_file_with_options(
        &mut self,
        path: &Path,
        opts: &AssetImportOptions,
    ) -> Result<AssetId, String> {
        let resolved_path = if path.is_absolute() || path.exists() {
            path.to_path_buf()
        } else if let Some(ref root) = self.base_dir {
            root.join(path)
        } else {
            path.to_path_buf()
        };
        let uri = normalize_uri_with_base(&resolved_path, self.base_dir.as_deref());
        let opts_hash = opts.cache_hash();
        let key = (uri.clone(), opts_hash);
        if let Some(&existing) = self.uri_opts_index.get(&key) {
            return Ok(existing);
        }
        let (mut wb, _) = load_asset_from_path_with_options(&resolved_path, opts)?;
        // Patch optional `<file>.matslot.bin` sidecar emitted by multi-material offline baking
        let sidecar_path = std::path::PathBuf::from(format!("{}.matslot.bin", resolved_path.display()));
        if let Ok(slot_bytes) = std::fs::read(&sidecar_path) {
            if slot_bytes.len() == wb.splats.len() * 2 {
                for (sp, ch) in wb.splats.iter_mut().zip(slot_bytes.chunks_exact(2)) {
                    let slot = u16::from_le_bytes([ch[0], ch[1]]);
                    let (kind, fp, seed) = unpack_kind_footprint(sp.cov1_kind[3]);
                    sp.cov1_kind[3] = pack_kind_footprint_mat(kind, fp, seed, slot);
                }
            }
        }
        let id = self.alloc_id();
        let (bounds_min, bounds_max) = compute_bounds(&wb.splats);
        self.uri_opts_index.insert(key, id);
        if opts_hash == AssetImportOptions::default().cache_hash() || !self.uri_index.contains_key(&uri) {
            self.uri_index.insert(uri.clone(), id);
        }
        self.file_load_count += 1;
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: wb.name,
                source_uri: Some(uri),
                splats: wb.splats,
                materials: wb.materials,
                skin_weights: wb.skin_weights,
                skeleton: wb.skeleton,
                animations: wb.animations,
                import_warnings: wb.import_warnings,
                extra_meta: Vec::new(),
                sh: wb.sh,
                pbr: wb.pbr,
                oct12_normals: wb.oct12_normals,
                gstex: wb.gstex,
                bounds_min,
                bounds_max,
                content_hash: opts_hash ^ id.0,
                is_procedural: false,
            },
        );
        Ok(id)
    }

    /// Ensure an asset referenced by `source_uri` is loaded with default options.
    /// Also supports built-in `gaussian://<preset>[?count=N&seed=S]` volumetric Gaussian cloud URIs!
    pub fn ensure_uri_loaded(&mut self, uri: &str) -> Result<AssetId, String> {
        self.ensure_uri_loaded_with_options(uri, &AssetImportOptions::default())
    }

    /// Ensure an asset referenced by `source_uri` is loaded with specific `AssetImportOptions`.
    pub fn ensure_uri_loaded_with_options(
        &mut self,
        uri: &str,
        opts: &AssetImportOptions,
    ) -> Result<AssetId, String> {
        let opts_hash = opts.cache_hash();
        if let Some(&existing) = self.uri_opts_index.get(&(uri.to_string(), opts_hash)) {
            return Ok(existing);
        }
        if let Some(spec) = uri.strip_prefix("gaussian://") {
            let (preset, query) = spec.split_once('?').unwrap_or((spec, ""));
            let mut count = 256usize;
            let mut seed = 42u32;
            for kv in query.split('&') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "count" {
                        if let Ok(n) = v.parse::<usize>() {
                            count = n.clamp(16, 4096);
                        }
                    } else if k == "seed" {
                        if let Ok(s) = v.parse::<u32>() {
                            seed = s;
                        }
                    }
                }
            }
            let splats = engine_volume::bake_gaussian_cloud_preset(preset, count, seed);
            let id = self.insert_raw(format!("GaussianCloud({preset})"), Some(uri.to_string()), splats);
            self.uri_index.insert(uri.to_string(), id);
            self.uri_opts_index.insert((uri.to_string(), opts_hash), id);
            return Ok(id);
        }
        // 1. VFS-first load (handles shipped `.splaxpak` and WebGPU memory archives with zero disk files!)
        if let Some(src) = self.byte_source.clone() {
            let norm_input = uri.trim().replace('\\', "/");
            let candidate_uri = if src.exists(uri.trim()) {
                Some(uri.trim().to_string())
            } else if src.exists(&norm_input) {
                Some(norm_input.clone())
            } else if !norm_input.starts_with("res://") && !Path::new(uri.trim()).is_absolute() {
                let res_uri = format!(
                    "res://{}",
                    norm_input.trim_start_matches("./").trim_start_matches('/')
                );
                if src.exists(&res_uri) {
                    Some(res_uri)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(vfs_uri) = candidate_uri {
                if let Some(&existing) = self.uri_opts_index.get(&(vfs_uri.clone(), opts_hash)) {
                    return Ok(existing);
                }
                let bytes = src.read_bytes(&vfs_uri)?;
                let mut vfs_opts = opts.sanitized();
                vfs_opts.byte_source = Some(src.clone());
                vfs_opts.base_uri = parent_uri(&vfs_uri);
                let path_hint = Path::new(&vfs_uri);
                let asset_name = path_hint
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Packed Asset")
                    .to_string();
                let ext = path_hint
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let src_for_sidecar = src.clone();
                let mut wb = if ext == "ron" || ext == "json" {
                    let txt = String::from_utf8(bytes)
                        .map_err(|e| format!("Asset '{vfs_uri}' is not valid UTF-8: {e}"))?;
                    let script = if ext == "json" {
                        serde_json::from_str::<engine_splat::scene_script::SceneScript>(&txt)
                            .map_err(|e| format!("Invalid SceneScript JSON '{vfs_uri}': {e}"))?
                    } else {
                        ron::from_str::<engine_splat::scene_script::SceneScript>(&txt)
                            .map_err(|e| format!("Invalid SceneScript RON '{vfs_uri}': {e}"))?
                    };
                    engine_splat::baker::bake_scene_script(&script, vfs_opts.res)
                } else {
                    let format = crate::codecs::AssetFormat::from_path(path_hint).ok_or_else(|| {
                        format!(
                            "Unsupported packed 3D asset extension on '{vfs_uri}'. Supported: .ply, .compressed.ply, .spz, .splat, .bin, .glb, .gltf, .obj, .vox, .ron, .json"
                        )
                    })?;
                    let (wb, _) =
                        crate::codecs::import_splats_from_bytes(&asset_name, &bytes, format, &vfs_opts)?;
                    wb
                };
                let sidecar_uri = format!("{vfs_uri}.matslot.bin");
                if let Ok(slot_bytes) = src_for_sidecar.read_bytes(&sidecar_uri) {
                    if slot_bytes.len() == wb.splats.len() * 2 {
                        for (sp, ch) in wb.splats.iter_mut().zip(slot_bytes.chunks_exact(2)) {
                            let slot = u16::from_le_bytes([ch[0], ch[1]]);
                            let (kind, fp, seed) = unpack_kind_footprint(sp.cov1_kind[3]);
                            sp.cov1_kind[3] = pack_kind_footprint_mat(kind, fp, seed, slot);
                        }
                    }
                }

                let id = self.alloc_id();
                let is_empty = wb.splats.is_empty();
                let (bounds_min, bounds_max) = compute_bounds(&wb.splats);
                self.uri_opts_index.insert((uri.to_string(), opts_hash), id);
                self.uri_opts_index.insert((vfs_uri.clone(), opts_hash), id);
                if opts_hash == AssetImportOptions::default().cache_hash()
                    || !self.uri_index.contains_key(uri)
                {
                    self.uri_index.insert(uri.to_string(), id);
                    self.uri_index.insert(vfs_uri.clone(), id);
                }
                self.file_load_count += 1;
                if is_empty {
                    self.record_load_error(uri, format!("Loaded asset '{vfs_uri}' contains 0 splats"));
                } else {
                    self.clear_load_error(uri);
                }
                self.assets.insert(
                    id,
                    SplatAsset {
                        id,
                        name: wb.name,
                        source_uri: Some(vfs_uri),
                        splats: wb.splats,
                        materials: wb.materials,
                        skin_weights: wb.skin_weights,
                        skeleton: wb.skeleton,
                        animations: wb.animations,
                        import_warnings: wb.import_warnings,
                        extra_meta: Vec::new(),
                        sh: wb.sh,
                        pbr: wb.pbr,
                        oct12_normals: wb.oct12_normals,
                        gstex: wb.gstex,
                        bounds_min,
                        bounds_max,
                        content_hash: opts_hash ^ id.0,
                        is_procedural: false,
                    },
                );
                return Ok(id);
            }
        }

        // 2. Fallback to host filesystem resolution
        let resolved = self.resolve_uri_path(uri);
        let norm = normalize_uri_with_base(&resolved, self.base_dir.as_deref());
        if let Some(&existing) = self.uri_opts_index.get(&(norm, opts_hash)) {
            return Ok(existing);
        }
        let abs_norm = normalize_uri(&resolved);
        if let Some(&existing) = self.uri_opts_index.get(&(abs_norm, opts_hash)) {
            return Ok(existing);
        }
        match self.load_file_with_options(&resolved, opts) {
            Ok(id) => {
                if self.assets.get(&id).is_some_and(|a| a.splats.is_empty()) {
                    self.record_load_error(
                        uri,
                        format!(
                            "Loaded asset '{}' (resolved: '{}') contains 0 splats",
                            uri.trim(),
                            resolved.display()
                        ),
                    );
                } else {
                    self.clear_load_error(uri);
                }
                Ok(id)
            }
            Err(err) => {
                let root_hint = match &self.base_dir {
                    Some(root) => format!("project_root='{}'", root.display()),
                    None => "project_root=<unset; pass --project <dir> or run inside project dir>"
                        .to_string(),
                };
                let full_err = format!(
                    "{err} (uri='{}', resolved='{}', {root_hint})",
                    uri.trim(),
                    resolved.display()
                );
                Err(full_err)
            }
        }
    }

    /// Look up or lazily bake a procedural local-space `SplatAsset` keyed by `content_hash`.
    /// If `content_hash` is already cached, returns immediately with ZERO baking and ZERO `bake_count` increment!
    pub fn get_or_bake_procedural<F>(
        &mut self,
        content_hash: u64,
        name: impl Into<String>,
        bake_fn: F,
    ) -> AssetId
    where
        F: FnOnce() -> Vec<SplatGpu>,
    {
        self.get_or_bake_procedural_with_meta(content_hash, name, move || (bake_fn(), Vec::new()))
    }

    /// Look up or lazily bake a procedural local-space `SplatAsset` plus parallel per-splat metadata
    /// (e.g. Terrain chunk trail reaction tags) keyed by `content_hash`.
    pub fn get_or_bake_procedural_with_meta<F>(
        &mut self,
        content_hash: u64,
        name: impl Into<String>,
        bake_fn: F,
    ) -> AssetId
    where
        F: FnOnce() -> (Vec<SplatGpu>, Vec<u8>),
    {
        if let Some(&existing) = self.proc_hash_index.get(&content_hash) {
            return existing;
        }
        let (splats, extra_meta) = bake_fn();
        let id = self.alloc_id();
        let (bounds_min, bounds_max) = compute_bounds(&splats);
        self.proc_hash_index.insert(content_hash, id);
        self.bake_count += 1;
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: name.into(),
                source_uri: None,
                splats,
                materials: Vec::new(),
                skin_weights: Vec::new(),
                skeleton: None,
                animations: Vec::new(),
                import_warnings: Vec::new(),
                extra_meta,
                sh: SplatShData::default(),
                pbr: SplatPbrData::default(),
                oct12_normals: false,
                gstex: engine_splat::types::SplatGstexData::default(),
                bounds_min,
                bounds_max,
                content_hash,
                is_procedural: true,
            },
        );
        id
    }

    /// Invalidate all cached variants of an external asset URI (e.g. for live Re-import or disk hot-reload).
    /// Returns the removed `AssetId`s so callers can evict matching GPU pool handles.
    pub fn invalidate_uri(&mut self, uri: &str) -> Vec<AssetId> {
        let trimmed = uri.trim();
        let resolved = self.resolve_uri_path(trimmed);
        let norm_rel = normalize_uri_with_base(&resolved, self.base_dir.as_deref());
        let norm_abs = normalize_uri(&resolved);
        let norm_slash = trimmed.replace('\\', "/");

        let matches_target = |candidate: &str| -> bool {
            candidate == trimmed
                || candidate == norm_rel
                || candidate == norm_abs
                || candidate == norm_slash
        };

        let mut removed_ids: Vec<AssetId> = Vec::new();
        self.uri_opts_index.retain(|(k_uri, _), &mut id| {
            if matches_target(k_uri) {
                if !removed_ids.contains(&id) {
                    removed_ids.push(id);
                }
                false
            } else {
                true
            }
        });
        self.uri_index.retain(|k_uri, &mut id| {
            if matches_target(k_uri) {
                if !removed_ids.contains(&id) {
                    removed_ids.push(id);
                }
                false
            } else {
                true
            }
        });
        for id in &removed_ids {
            self.assets.remove(id);
        }
        self.volume_uri_cache.retain(|k_uri, _| !matches_target(k_uri));
        removed_ids
    }

    /// Invalidate ALL external disk/VFS-backed cached assets (3DGS/Mesh URIs, `.cvol` volumes,
    /// external destructible voxel meshes, and cached load diagnostics) while keeping purely
    /// in-memory procedural SDF bakes intact. Used by Studio's Unity-style `Ctrl+R` Refresh.
    pub fn invalidate_all_disk_assets(&mut self) -> usize {
        let mut removed_ids: Vec<AssetId> = Vec::new();
        for (_, id) in self.uri_opts_index.drain() {
            if !removed_ids.contains(&id) {
                removed_ids.push(id);
            }
        }
        for (_, id) in self.uri_index.drain() {
            if !removed_ids.contains(&id) {
                removed_ids.push(id);
            }
        }
        for id in &removed_ids {
            self.assets.remove(id);
        }
        let vol_count = self.volume_uri_cache.len();
        self.volume_uri_cache.clear();
        let vox_count = self.destruct_voxel_cache.len();
        self.destruct_voxel_cache.clear();
        self.load_errors.clear();
        removed_ids.len() + vol_count + vox_count
    }

    /// Clear cached procedural bakes (e.g. when external image-backed `SpriteExtrudeComp` textures
    /// changed on disk during a full project asset refresh).
    pub fn invalidate_procedural_cache(&mut self) -> usize {
        let mut removed = 0usize;
        for (_, id) in self.proc_hash_index.drain() {
            if self.assets.remove(&id).is_some() {
                removed += 1;
            }
        }
        removed
    }

    /// Force-reload an external asset URI from disk/VFS with the specified `AssetImportOptions`.
    pub fn reload_uri(
        &mut self,
        uri: &str,
        opts: &AssetImportOptions,
    ) -> Result<AssetId, String> {
        let _ = self.invalidate_uri(uri);
        self.ensure_uri_loaded_with_options(uri, opts)
    }

    /// Load and cache a `.cvol` Smolder sparse volume asset from disk (deduplicated by URI).
    pub fn load_volume_file(&mut self, path: &Path) -> Result<Arc<VolumeAsset>, String> {
        self.ensure_volume_uri_loaded(&path.to_string_lossy())
    }

    /// Load and cache a `.cvol` Smolder sparse volume asset using VFS-first resolution
    /// (supports `.splaxpak` packed volumes as well as host disk files).
    pub fn ensure_volume_uri_loaded(&mut self, uri: &str) -> Result<Arc<VolumeAsset>, String> {
        let trimmed = uri.trim();
        let norm_key = trimmed.replace('\\', "/");
        if let Some(existing) = self
            .volume_uri_cache
            .get(trimmed)
            .or_else(|| self.volume_uri_cache.get(&norm_key))
        {
            return Ok(Arc::clone(existing));
        }
        let bytes = self.read_raw_uri_bytes(trimmed)?;
        let asset = Arc::new(VolumeAsset::from_bytes(&bytes)?);
        self.volume_uri_cache
            .insert(norm_key, Arc::clone(&asset));
        self.file_load_count += 1;
        Ok(asset)
    }

    /// Look up or lazily bake a built-in `.cvol` sparse brick volume preset (zero re-bake across frames).
    pub fn get_or_bake_volume_preset(
        &mut self,
        preset: VolumePresetKind,
        resolution: u32,
    ) -> Arc<VolumeAsset> {
        let res = resolution.clamp(12, 64);
        let key = (preset, res);
        if let Some(existing) = self.volume_preset_cache.get(&key) {
            return Arc::clone(existing);
        }
        let asset = Arc::new(bake_preset_volume(&VolumeBakeConfig {
            name: preset.label().to_string(),
            preset,
            resolution: res,
            frames: 8,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: true,
        }));
        self.volume_preset_cache.insert(key, Arc::clone(&asset));
        self.bake_count += 1;
        asset
    }

    pub fn volume_cache_count(&self) -> usize {
        self.volume_uri_cache.len() + self.volume_preset_cache.len()
    }
}

fn normalize_uri(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/")
}

fn normalize_uri_with_base(path: &Path, base_dir: Option<&Path>) -> String {
    if let Some(root) = base_dir {
        let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let canon_path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        if let Ok(rel) = canon_path.strip_prefix(&canon_root) {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let rel_str = rel_str.trim_start_matches('/');
            return format!("res://{rel_str}");
        }
    }
    normalize_uri(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::render_settings::{AnimMode, FootprintShape};

    #[test]
    fn procedural_asset_cache_avoids_redundant_bakes() {
        let mut server = AssetServer::new();
        let h = 0xDEAD_BEEF_1234_5678u64;
        let a1 = server.get_or_bake_procedural(h, "TestSphere", || {
            vec![SplatGpu::new(
                Vec3::ZERO,
                1.0,
                [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                [255, 100, 100],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )]
        });
        assert_eq!(server.bake_count(), 1);
        let a2 = server.get_or_bake_procedural(h, "TestSphere", || {
            panic!("should hit cache without re-baking")
        });
        assert_eq!(a1, a2);
        assert_eq!(server.bake_count(), 1);
    }

    #[test]
    fn invalidate_all_disk_assets_evicts_uri_entries_and_errors_but_keeps_procedural_cache() {
        let mut server = AssetServer::new();
        let splat = SplatGpu::new(
            Vec3::ZERO,
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [200, 200, 200],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let proc_id = server.get_or_bake_procedural(0x1122_3344, "Proc", || vec![splat]);
        let ext_id = server.insert_raw(
            "ExternalProp",
            Some("res://assets/prop.spxg2".into()),
            vec![splat],
        );
        server.uri_index.insert("res://assets/prop.spxg2".into(), ext_id);
        server.record_load_error("res://assets/missing.glb", "not found".into());

        let cleared = server.invalidate_all_disk_assets();
        assert!(cleared >= 1);
        assert!(server.get(ext_id).is_none(), "disk URI asset must be evicted");
        assert!(server.get(proc_id).is_some(), "pure procedural SDF bake must remain cached");
        assert!(server.last_load_error("res://assets/missing.glb").is_none());
    }
}
