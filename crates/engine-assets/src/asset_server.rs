use crate::codecs::AssetImportOptions;
use crate::loader::load_asset_from_path_with_options;
use engine_core::render_settings::AssetId;
use engine_splat::types::{SplatGpu, compute_bounds};
use glam::Vec3;
use std::collections::HashMap;
use std::path::Path;

/// Immutable local-space Gaussian Splat asset owned by `AssetServer`.
/// Can originate either from an external file (`.glb`, `.gltf`, `.obj`, `.vox`, `.spz`,
/// `.compressed.ply`, `.ply`, `.splat`, `.bin`) or a cached procedural generator.
#[derive(Clone, Debug)]
pub struct SplatAsset {
    pub id: AssetId,
    pub name: String,
    pub source_uri: Option<String>,
    pub splats: Vec<SplatGpu>,
    /// Optional per-splat sidecar metadata (e.g. TerrainTrail reaction codes cached per chunk).
    pub extra_meta: Vec<u8>,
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

/// Central asset cache & loader for CodeClaw Engine.
/// Deduplicates external files by `(path URI, import options hash)` and procedural bakes by
/// content hash so moving/rotating/hiding entities or reloading identical assets incurs ZERO CPU re-baking.
#[derive(Default)]
pub struct AssetServer {
    assets: HashMap<AssetId, SplatAsset>,
    uri_index: HashMap<String, AssetId>,
    uri_opts_index: HashMap<(String, u64), AssetId>,
    proc_hash_index: HashMap<u64, AssetId>,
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
            next_id: 1,
            bake_count: 0,
            file_load_count: 0,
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
                extra_meta: Vec::new(),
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
        let uri = normalize_uri(path);
        let opts_hash = opts.cache_hash();
        let key = (uri.clone(), opts_hash);
        if let Some(&existing) = self.uri_opts_index.get(&key) {
            return Ok(existing);
        }
        let (wb, _) = load_asset_from_path_with_options(path, opts)?;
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
                extra_meta: Vec::new(),
                bounds_min,
                bounds_max,
                content_hash: opts_hash ^ id.0,
                is_procedural: false,
            },
        );
        Ok(id)
    }

    /// Ensure an asset referenced by `source_uri` is loaded with default options.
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
        let norm = normalize_uri(Path::new(uri));
        if let Some(&existing) = self.uri_opts_index.get(&(norm, opts_hash)) {
            return Ok(existing);
        }
        self.load_file_with_options(Path::new(uri), opts)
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
                extra_meta,
                bounds_min,
                bounds_max,
                content_hash,
                is_procedural: true,
            },
        );
        id
    }
}

fn normalize_uri(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/")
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
}
