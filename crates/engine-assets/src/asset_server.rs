use crate::loader::load_asset_from_path;
use engine_core::render_settings::AssetId;
use engine_splat::types::{SplatGpu, compute_bounds};
use engine_volume::{VolumeAsset, VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
use glam::Vec3;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Immutable local-space Gaussian Splat asset owned by `AssetServer`.
/// Can originate either from an external file (`.ply`, `.splat`, `.bin`) or a cached
/// procedural generator (`ProceduralSdfComp`, `CsgGroupComp`, `ParticleVolumeComp`, `ClothSheetComp`).
#[derive(Clone, Debug)]
pub struct SplatAsset {
    pub id: AssetId,
    pub name: String,
    pub source_uri: Option<String>,
    pub splats: Vec<SplatGpu>,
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
/// Deduplicates external files by path URI and procedural bakes by content hash so
/// moving/rotating/hiding entities or reloading identical assets incurs ZERO CPU re-baking.
#[derive(Default)]
pub struct AssetServer {
    assets: HashMap<AssetId, SplatAsset>,
    uri_index: HashMap<String, AssetId>,
    proc_hash_index: HashMap<u64, AssetId>,
    volume_uri_cache: HashMap<String, Arc<VolumeAsset>>,
    volume_preset_cache: HashMap<(VolumePresetKind, u32), Arc<VolumeAsset>>,
    next_id: u64,
    bake_count: u64,
    file_load_count: u64,
}

impl AssetServer {
    pub fn new() -> Self {
        Self {
            assets: HashMap::new(),
            uri_index: HashMap::new(),
            proc_hash_index: HashMap::new(),
            volume_uri_cache: HashMap::new(),
            volume_preset_cache: HashMap::new(),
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
            self.uri_index.insert(uri.clone(), id);
        }
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: name.into(),
                source_uri,
                splats,
                bounds_min,
                bounds_max,
                content_hash: id.0,
                is_procedural: false,
            },
        );
        id
    }

    /// Load an external `.ply`, `.splat`, or `.bin` file into local-space `AssetServer` cache (deduplicated by URI).
    pub fn load_file(&mut self, path: &Path) -> Result<AssetId, String> {
        let uri = normalize_uri(path);
        if let Some(&existing) = self.uri_index.get(&uri) {
            return Ok(existing);
        }
        let (wb, _) = load_asset_from_path(path, None)?;
        let id = self.alloc_id();
        let (bounds_min, bounds_max) = compute_bounds(&wb.splats);
        self.uri_index.insert(uri.clone(), id);
        self.file_load_count += 1;
        self.assets.insert(
            id,
            SplatAsset {
                id,
                name: wb.name,
                source_uri: Some(uri),
                splats: wb.splats,
                bounds_min,
                bounds_max,
                content_hash: id.0,
                is_procedural: false,
            },
        );
        Ok(id)
    }

    /// Ensure an asset referenced by `source_uri` is loaded (used when deserializing saved scenes).
    /// Also supports built-in `gaussian://<preset>[?count=N&seed=S]` volumetric Gaussian cloud URIs!
    pub fn ensure_uri_loaded(&mut self, uri: &str) -> Result<AssetId, String> {
        if let Some(&existing) = self.uri_index.get(uri) {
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
            return Ok(id);
        }
        let norm = normalize_uri(Path::new(uri));
        if let Some(&existing) = self.uri_index.get(&norm) {
            return Ok(existing);
        }
        self.load_file(Path::new(uri))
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
        if let Some(&existing) = self.proc_hash_index.get(&content_hash) {
            return existing;
        }
        let splats = bake_fn();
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
                bounds_min,
                bounds_max,
                content_hash,
                is_procedural: true,
            },
        );
        id
    }

    /// Load and cache a `.cvol` Smolder sparse volume asset from disk (deduplicated by URI).
    pub fn load_volume_file(&mut self, path: &Path) -> Result<Arc<VolumeAsset>, String> {
        let uri = normalize_uri(path);
        if let Some(existing) = self.volume_uri_cache.get(&uri) {
            return Ok(Arc::clone(existing));
        }
        let asset = Arc::new(VolumeAsset::load_from_file(path)?);
        self.volume_uri_cache.insert(uri, Arc::clone(&asset));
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
