use crate::manifest::{PROJECT_MANIFEST_FILENAME, ProjectManifest};
use crate::pak::{CHUNKS_MANIFEST_FILENAME, ChunkManifest, SplaxPakArchive, normalize_rel_path};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

/// Pluggable sandboxed persistence backend for `user://` data (OS filesystem on Desktop/Mobile,
/// in-memory + browser localStorage/IndexedDB sync on WebAssembly).
pub trait UserStorage: Send + Sync {
    fn write_bytes(&self, rel: &str, data: &[u8]) -> Result<(), String>;
    fn read_bytes(&self, rel: &str) -> Result<Vec<u8>, String>;
    fn exists(&self, rel: &str) -> bool;
    fn delete(&self, rel: &str) -> Result<bool, String>;
    fn list(&self, rel_dir: &str) -> Vec<String>;
}

/// Native filesystem `UserStorage` rooted at a sandboxed per-game save directory.
pub struct FsUserStorage {
    root: PathBuf,
}

impl FsUserStorage {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }
}

impl UserStorage for FsUserStorage {
    fn write_bytes(&self, rel: &str, data: &[u8]) -> Result<(), String> {
        let target = self.root.join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create user save dir: {e}"))?;
        }
        std::fs::write(&target, data).map_err(|e| format!("Failed to write user://{rel}: {e}"))
    }

    fn read_bytes(&self, rel: &str) -> Result<Vec<u8>, String> {
        let target = self.root.join(rel);
        std::fs::read(&target).map_err(|e| format!("Failed to read user://{rel}: {e}"))
    }

    fn exists(&self, rel: &str) -> bool {
        self.root.join(rel).is_file()
    }

    fn delete(&self, rel: &str) -> Result<bool, String> {
        let target = self.root.join(rel);
        if target.is_file() {
            std::fs::remove_file(&target)
                .map_err(|e| format!("Failed to delete user://{rel}: {e}"))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn list(&self, rel_dir: &str) -> Vec<String> {
        let dir = if rel_dir.is_empty() {
            self.root.clone()
        } else {
            self.root.join(rel_dir)
        };
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    if rel_dir.is_empty() {
                        out.push(name.to_string());
                    } else {
                        out.push(format!("{rel_dir}/{name}"));
                    }
                }
            }
        }
        out.sort();
        out
    }
}

/// Thread-safe in-memory `UserStorage` (used on WebAssembly before/alongside browser storage flush and in tests).
#[derive(Default)]
pub struct MemoryUserStorage {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl MemoryUserStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot_all(&self) -> BTreeMap<String, Vec<u8>> {
        self.files.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn hydrate(&self, entries: BTreeMap<String, Vec<u8>>) {
        if let Ok(mut g) = self.files.lock() {
            *g = entries;
        }
    }
}

impl UserStorage for MemoryUserStorage {
    fn write_bytes(&self, rel: &str, data: &[u8]) -> Result<(), String> {
        self.files
            .lock()
            .map_err(|_| "MemoryUserStorage poisoned".to_string())?
            .insert(rel.to_string(), data.to_vec());
        Ok(())
    }

    fn read_bytes(&self, rel: &str) -> Result<Vec<u8>, String> {
        self.files
            .lock()
            .map_err(|_| "MemoryUserStorage poisoned".to_string())?
            .get(rel)
            .cloned()
            .ok_or_else(|| format!("user://{rel} not found"))
    }

    fn exists(&self, rel: &str) -> bool {
        self.files
            .lock()
            .map(|g| g.contains_key(rel))
            .unwrap_or(false)
    }

    fn delete(&self, rel: &str) -> Result<bool, String> {
        Ok(self
            .files
            .lock()
            .map_err(|_| "MemoryUserStorage poisoned".to_string())?
            .remove(rel)
            .is_some())
    }

    fn list(&self, rel_dir: &str) -> Vec<String> {
        let prefix = if rel_dir.is_empty() {
            String::new()
        } else {
            format!("{rel_dir}/")
        };
        self.files
            .lock()
            .map(|g| {
                g.keys()
                    .filter(|k| prefix.is_empty() || k.starts_with(&prefix))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Unified Virtual File System bridging Dev (`DirVfs`) and Shipping (`SplaxPakVfs`) closed-source runtimes.
pub trait Vfs: Send + Sync {
    fn is_shipping(&self) -> bool;
    fn project_root(&self) -> Option<&Path>;
    fn user_data_root(&self) -> &Path;
    fn read_res_bytes(&self, uri: &str) -> Result<Vec<u8>, String>;
    fn read_res_string(&self, uri: &str) -> Result<String, String> {
        let bytes = self.read_res_bytes(uri)?;
        String::from_utf8(bytes)
            .map_err(|e| format!("Resource '{uri}' is not valid UTF-8: {e}"))
    }
    fn exists_res(&self, uri: &str) -> bool;
    fn list_res_dir(&self, uri_dir: &str) -> Vec<String>;
    /// Optional native filesystem path for Dev-mode tools (returns `None` when inside `.splaxpak`).
    fn resolve_native_path(&self, uri: &str) -> Option<PathBuf>;

    /// Sandboxed `user://` persistence API (never escapes `user_data_root`).
    fn write_user_bytes(&self, uri: &str, data: &[u8]) -> Result<(), String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        let target = self.user_data_root().join(&rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create user save dir: {e}"))?;
        }
        std::fs::write(&target, data)
            .map_err(|e| format!("Failed to write user://{rel}: {e}"))
    }

    fn read_user_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        let target = self.user_data_root().join(&rel);
        std::fs::read(&target).map_err(|e| format!("Failed to read user://{rel}: {e}"))
    }

    fn exists_user(&self, uri: &str) -> bool {
        normalize_rel_path(uri)
            .ok()
            .filter(|r| !r.is_empty())
            .map(|rel| self.user_data_root().join(rel).is_file())
            .unwrap_or(false)
    }

    fn delete_user(&self, uri: &str) -> Result<bool, String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        let target = self.user_data_root().join(&rel);
        if target.is_file() {
            std::fs::remove_file(&target)
                .map_err(|e| format!("Failed to delete user://{rel}: {e}"))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn list_user(&self, uri_dir: &str) -> Vec<String> {
        let rel = normalize_rel_path(uri_dir).unwrap_or_default();
        let dir = if rel.is_empty() {
            self.user_data_root().to_path_buf()
        } else {
            self.user_data_root().join(&rel)
        };
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    if rel.is_empty() {
                        out.push(name.to_string());
                    } else {
                        out.push(format!("{rel}/{name}"));
                    }
                }
            }
        }
        out.sort();
        out
    }
}

/// Development / Studio / CLI filesystem VFS rooted at an external game project directory.
pub struct DirVfs {
    root: PathBuf,
    user_root: PathBuf,
}

impl DirVfs {
    pub fn new(root: PathBuf, user_root: PathBuf) -> Self {
        let canonical = std::fs::canonicalize(&root).unwrap_or(root);
        Self {
            root: canonical,
            user_root,
        }
    }

    /// Convert an absolute disk path inside `project_root` into a portable `res://...` URI.
    pub fn relativize_to_res(&self, path: &Path) -> Option<String> {
        let canon = std::fs::canonicalize(path).ok()?;
        let rel = canon.strip_prefix(&self.root).ok()?;
        let s = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join("/");
        Some(format!("res://{s}"))
    }
}

impl Vfs for DirVfs {
    fn is_shipping(&self) -> bool {
        false
    }

    fn project_root(&self) -> Option<&Path> {
        Some(&self.root)
    }

    fn user_data_root(&self) -> &Path {
        &self.user_root
    }

    fn read_res_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        let rel = normalize_rel_path(uri)?;
        let full = self.root.join(&rel);
        let canon = std::fs::canonicalize(&full)
            .map_err(|e| format!("Resource 'res://{rel}' not found: {e}"))?;
        if !canon.starts_with(&self.root) {
            return Err(format!(
                "Resource 'res://{rel}' escapes project root boundary"
            ));
        }
        std::fs::read(&canon).map_err(|e| format!("Failed to read 'res://{rel}': {e}"))
    }

    fn exists_res(&self, uri: &str) -> bool {
        let Ok(rel) = normalize_rel_path(uri) else {
            return false;
        };
        let full = self.root.join(rel);
        std::fs::canonicalize(&full)
            .map(|c| c.starts_with(&self.root) && c.is_file())
            .unwrap_or(false)
    }

    fn list_res_dir(&self, uri_dir: &str) -> Vec<String> {
        let Ok(rel) = normalize_rel_path(uri_dir) else {
            return Vec::new();
        };
        let dir = if rel.is_empty() {
            self.root.clone()
        } else {
            self.root.join(&rel)
        };
        let mut out = Vec::new();
        fn walk_dir(root: &Path, base_dir: &Path, prefix: &str, out: &mut Vec<String>) {
            let Ok(rd) = std::fs::read_dir(base_dir) else {
                return;
            };
            for ent in rd.flatten() {
                let path = ent.path();
                let Ok(meta) = std::fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    continue;
                }
                let Some(name) = ent.file_name().to_str().map(|s| s.to_string()) else {
                    continue;
                };
                let joined = if prefix.is_empty() {
                    name
                } else {
                    format!("{prefix}/{name}")
                };
                if meta.is_dir() {
                    walk_dir(root, &path, &joined, out);
                } else if meta.is_file() {
                    if let Ok(canon) = std::fs::canonicalize(&path) {
                        if !canon.starts_with(root) {
                            continue;
                        }
                    }
                    out.push(joined);
                }
            }
        }
        walk_dir(&self.root, &dir, &rel, &mut out);
        out.sort();
        out
    }

    fn resolve_native_path(&self, uri: &str) -> Option<PathBuf> {
        let rel = normalize_rel_path(uri).ok()?;
        let full = self.root.join(rel);
        if full.exists() || std::fs::symlink_metadata(&full).is_ok() {
            let canon = std::fs::canonicalize(&full).ok()?;
            if canon.starts_with(&self.root) {
                return Some(canon);
            }
            return None;
        }
        Some(full)
    }
}

/// Shipping read-only `.splaxpak` VFS for closed-source `splax-player` / `splax-player-web` / mobile distribution.
/// Supports L3 multi-pak chunking & hot-patch mounting: later-mounted chunk archives take lookup
/// precedence over earlier archives so DLC/patch chunks can extend or override base assets cleanly.
pub struct SplaxPakVfs {
    archives: RwLock<Vec<SplaxPakArchive>>,
    user_root: PathBuf,
    user_storage: Arc<dyn UserStorage>,
}

impl SplaxPakVfs {
    pub fn open(pak_path: &Path, user_root: PathBuf) -> Result<Self, String> {
        let archive = SplaxPakArchive::open_file(pak_path)?;
        let vfs = Self::from_archive(archive, user_root);
        // Auto-mount any sibling `chunks.manifest.json` chunks marked `preload: true`
        if let Some(dir) = pak_path.parent() {
            let manifest_path = dir.join(CHUNKS_MANIFEST_FILENAME);
            if manifest_path.is_file() {
                if let Ok(txt) = std::fs::read_to_string(&manifest_path) {
                    if let Ok(cm) = serde_json::from_str::<ChunkManifest>(&txt) {
                        for chunk in cm.chunks.iter().filter(|c| c.preload) {
                            let cpath = dir.join(&chunk.file);
                            if cpath.is_file() {
                                let _ = vfs.mount_pak_file(&cpath);
                            }
                        }
                    }
                }
            }
        }
        Ok(vfs)
    }

    pub fn from_archive(archive: SplaxPakArchive, user_root: PathBuf) -> Self {
        let user_storage: Arc<dyn UserStorage> = Arc::new(FsUserStorage::new(user_root.clone()));
        Self {
            archives: RwLock::new(vec![archive]),
            user_root,
            user_storage,
        }
    }

    /// Construct a pure-memory `.splaxpak` VFS (ideal for WebGPU WASM & Mobile AssetManager).
    pub fn from_archive_with_storage(
        archive: SplaxPakArchive,
        user_storage: Arc<dyn UserStorage>,
    ) -> Self {
        Self {
            archives: RwLock::new(vec![archive]),
            user_root: PathBuf::from("user://"),
            user_storage,
        }
    }

    /// Mount an additional `.splaxpak` chunk or patch archive from disk at runtime (L3).
    pub fn mount_pak_file(&self, pak_path: &Path) -> Result<usize, String> {
        let archive = SplaxPakArchive::open_file(pak_path)?;
        let count = archive.entry_count();
        self.archives
            .write()
            .map_err(|_| "SplaxPakVfs archive lock poisoned".to_string())?
            .push(archive);
        Ok(count)
    }

    /// Mount an additional `.splaxpak` chunk or patch archive from in-memory bytes (e.g. CDN fetch).
    pub fn mount_pak_bytes(&self, bytes: Vec<u8>) -> Result<usize, String> {
        let archive = SplaxPakArchive::from_bytes(bytes)?;
        let count = archive.entry_count();
        self.archives
            .write()
            .map_err(|_| "SplaxPakVfs archive lock poisoned".to_string())?
            .push(archive);
        Ok(count)
    }

    pub fn mounted_pak_count(&self) -> usize {
        self.archives.read().map(|g| g.len()).unwrap_or(0)
    }
}

impl Vfs for SplaxPakVfs {
    fn is_shipping(&self) -> bool {
        true
    }

    fn project_root(&self) -> Option<&Path> {
        None
    }

    fn user_data_root(&self) -> &Path {
        &self.user_root
    }

    fn read_res_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        let guard = self
            .archives
            .read()
            .map_err(|_| "SplaxPakVfs archive lock poisoned".to_string())?;
        // Reverse order: later-mounted chunks / patches take precedence over base pak
        for arch in guard.iter().rev() {
            if arch.exists(uri) {
                return arch.read_bytes(uri);
            }
        }
        Err(format!("Asset '{uri}' not found in any mounted .splaxpak"))
    }

    fn exists_res(&self, uri: &str) -> bool {
        self.archives
            .read()
            .map(|g| g.iter().rev().any(|a| a.exists(uri)))
            .unwrap_or(false)
    }

    fn list_res_dir(&self, uri_dir: &str) -> Vec<String> {
        let Ok(guard) = self.archives.read() else {
            return Vec::new();
        };
        let mut merged = BTreeSet::new();
        for arch in guard.iter() {
            for item in arch.list_prefix(uri_dir) {
                merged.insert(item);
            }
        }
        merged.into_iter().collect()
    }

    fn resolve_native_path(&self, _uri: &str) -> Option<PathBuf> {
        None
    }

    fn write_user_bytes(&self, uri: &str, data: &[u8]) -> Result<(), String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        self.user_storage.write_bytes(&rel, data)
    }

    fn read_user_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        self.user_storage.read_bytes(&rel)
    }

    fn exists_user(&self, uri: &str) -> bool {
        normalize_rel_path(uri)
            .ok()
            .filter(|r| !r.is_empty())
            .map(|rel| self.user_storage.exists(&rel))
            .unwrap_or(false)
    }

    fn delete_user(&self, uri: &str) -> Result<bool, String> {
        let rel = normalize_rel_path(uri)?;
        if rel.is_empty() {
            return Err("user:// path cannot be empty".to_string());
        }
        self.user_storage.delete(&rel)
    }

    fn list_user(&self, uri_dir: &str) -> Vec<String> {
        let rel = normalize_rel_path(uri_dir).unwrap_or_default();
        self.user_storage.list(&rel)
    }
}

/// Active project context owning `ProjectManifest` + `Arc<dyn Vfs>`.
#[derive(Clone)]
pub struct ProjectContext {
    pub manifest: ProjectManifest,
    pub vfs: Arc<dyn Vfs>,
    pub pak_path: Option<PathBuf>,
}

impl ProjectContext {
    /// Compute deterministic per-game sandbox save directory under OS persistent app data
    /// (Windows `%LOCALAPPDATA%`, macOS `~/Library/Application Support`, Linux `$XDG_DATA_HOME`
    /// or `~/.local/share`), falling back to OS temp directory only if no home/data env is set.
    pub fn default_user_data_dir(project_name: &str) -> PathBuf {
        let slug: String = project_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let slug = if slug.is_empty() {
            "SplaXGame".to_string()
        } else {
            slug
        };
        Self::default_user_data_base_dir().join("SplaXGames").join(slug)
    }

    fn default_user_data_base_dir() -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            if let Some(local) = std::env::var_os("LOCALAPPDATA") {
                return PathBuf::from(local);
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Some(home) = std::env::var_os("HOME") {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support");
            }
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
                return PathBuf::from(xdg);
            }
            if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
                return PathBuf::from(home).join(".local").join("share");
            }
        }
        std::env::temp_dir().join("SplaXData")
    }

    /// Locate a bundled `game.splaxpak` relative to an executable path:
    /// 1. Sibling `<exe_dir>/game.splaxpak` (Windows / Linux folder export)
    /// 2. macOS `.app` bundle `<exe_dir>/../Resources/game.splaxpak`
    pub fn find_bundled_pak_near_exe(exe_path: &Path) -> Option<PathBuf> {
        let exe_dir = exe_path.parent()?;
        let sibling_pak = exe_dir.join("game.splaxpak");
        if sibling_pak.is_file() {
            return Some(sibling_pak);
        }
        if let Some(contents_dir) = exe_dir.parent() {
            let macos_res_pak = contents_dir.join("Resources").join("game.splaxpak");
            if macos_res_pak.is_file() {
                return Some(macos_res_pak);
            }
        }
        None
    }

    /// Open a development game project directory containing `splax.project.ron`.
    pub fn open_dir(project_dir: &Path) -> Result<Self, String> {
        let manifest_path = project_dir.join(PROJECT_MANIFEST_FILENAME);
        let manifest = if manifest_path.is_file() {
            ProjectManifest::load_from_path(&manifest_path)?
        } else {
            let mut m = ProjectManifest::default();
            if let Some(name) = project_dir.file_name().and_then(|s| s.to_str()) {
                m.name = name.to_string();
                m.window.title = name.to_string();
            }
            m
        };
        let user_dir = Self::default_user_data_dir(&manifest.name);
        let vfs = Arc::new(DirVfs::new(project_dir.to_path_buf(), user_dir));
        Ok(Self {
            manifest,
            vfs,
            pak_path: None,
        })
    }

    /// Open a packed shipping `.splaxpak` archive (reads `res://splax.project.ron` inside archive in a single pass).
    pub fn open_pak(pak_path: &Path) -> Result<Self, String> {
        let archive = SplaxPakArchive::open_file(pak_path)?;
        let manifest = if archive.exists(PROJECT_MANIFEST_FILENAME) {
            let bytes = archive.read_bytes(PROJECT_MANIFEST_FILENAME)?;
            let txt = String::from_utf8(bytes)
                .map_err(|e| format!("Invalid UTF-8 in {PROJECT_MANIFEST_FILENAME}: {e}"))?;
            ProjectManifest::from_str_auto(&txt, Path::new(PROJECT_MANIFEST_FILENAME))?
        } else {
            ProjectManifest::default()
        };
        let user_dir = Self::default_user_data_dir(&manifest.name);
        let vfs = Arc::new(SplaxPakVfs::open(pak_path, user_dir)?);
        Ok(Self {
            manifest,
            vfs,
            pak_path: Some(pak_path.to_path_buf()),
        })
    }

    /// Open a `.splaxpak` directly from in-memory bytes (for WebAssembly `fetch("game.splaxpak")`
    /// and Android/iOS bundled assets) with a pluggable `UserStorage` backend.
    pub fn from_pak_bytes(
        bytes: Vec<u8>,
        user_storage: Arc<dyn UserStorage>,
    ) -> Result<Self, String> {
        let archive = SplaxPakArchive::from_bytes(bytes)?;
        let manifest = if archive.exists(PROJECT_MANIFEST_FILENAME) {
            let mbytes = archive.read_bytes(PROJECT_MANIFEST_FILENAME)?;
            let txt = String::from_utf8(mbytes)
                .map_err(|e| format!("Invalid UTF-8 in {PROJECT_MANIFEST_FILENAME}: {e}"))?;
            ProjectManifest::from_str_auto(&txt, Path::new(PROJECT_MANIFEST_FILENAME))?
        } else {
            ProjectManifest::default()
        };
        let vfs = Arc::new(SplaxPakVfs::from_archive_with_storage(archive, user_storage));
        Ok(Self {
            manifest,
            vfs,
            pak_path: None,
        })
    }

    /// Discover project context using closed-source launch precedence:
    /// 1. Explicit `.splaxpak` or project directory or file inside a project directory
    /// 2. Sibling `game.splaxpak` next to executable
    /// 3. Sibling `splax.project.ron` next to executable or in CWD
    /// 4. Fallback `DirVfs` at CWD with default `ProjectManifest`.
    pub fn discover(explicit: Option<&Path>) -> Result<Self, String> {
        if let Some(p) = explicit {
            if p.extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("splaxpak"))
                .unwrap_or(false)
            {
                return Self::open_pak(p);
            }
            if p.is_dir() {
                return Self::open_dir(p);
            }
            if p.file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case(PROJECT_MANIFEST_FILENAME))
                .unwrap_or(false)
            {
                let dir = p.parent().unwrap_or_else(|| Path::new("."));
                return Self::open_dir(dir);
            }
            // Walk up ancestors from a scene file to find nearest `splax.project.ron`
            if let Some(root) = find_ancestor_project_root(p) {
                return Self::open_dir(&root);
            }
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    return Self::open_dir(parent);
                }
            }
        }

        if let Ok(exe) = std::env::current_exe() {
            // Check for single-file embedded `.splaxpak` trailer first (`SPLXTRL1`)
            if let Ok(Some(archive)) = SplaxPakArchive::open_from_exe_trailer(&exe) {
                let manifest = if archive.exists(PROJECT_MANIFEST_FILENAME) {
                    let bytes = archive.read_bytes(PROJECT_MANIFEST_FILENAME)?;
                    let txt = String::from_utf8(bytes)
                        .map_err(|e| format!("Invalid UTF-8 in {PROJECT_MANIFEST_FILENAME}: {e}"))?;
                    ProjectManifest::from_str_auto(&txt, Path::new(PROJECT_MANIFEST_FILENAME))?
                } else {
                    ProjectManifest::default()
                };
                let user_dir = Self::default_user_data_dir(&manifest.name);
                let vfs = Arc::new(SplaxPakVfs::from_archive(archive, user_dir));
                return Ok(Self {
                    manifest,
                    vfs,
                    pak_path: Some(exe),
                });
            }
            if let Some(bundled_pak) = Self::find_bundled_pak_near_exe(&exe) {
                return Self::open_pak(&bundled_pak);
            }
            if let Some(exe_dir) = exe.parent() {
                if exe_dir.join(PROJECT_MANIFEST_FILENAME).is_file() {
                    return Self::open_dir(exe_dir);
                }
            }
        }

        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if let Some(root) = find_ancestor_project_root(&cwd) {
            return Self::open_dir(&root);
        }
        Self::open_dir(&cwd)
    }

    pub fn scripts_dir_native(&self) -> PathBuf {
        self.vfs
            .project_root()
            .map(|r| r.join(&self.manifest.paths.scripts))
            .unwrap_or_else(|| PathBuf::from(&self.manifest.paths.scripts))
    }

    pub fn plugins_dir_native(&self) -> Option<PathBuf> {
        let plat = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
        self.vfs
            .project_root()
            .map(|r| r.join(&self.manifest.paths.plugins).join(plat))
    }

    /// Resolve a `res://...` or relative URI into a native disk path when running on `DirVfs`.
    pub fn resolve_uri_to_native(&self, uri: &str) -> Option<PathBuf> {
        if uri.starts_with("res://") {
            self.vfs.resolve_native_path(uri)
        } else {
            let p = Path::new(uri);
            if p.is_absolute() {
                Some(p.to_path_buf())
            } else {
                self.vfs.project_root().map(|r| r.join(p))
            }
        }
    }

    /// Convert a path under `project_root` into portable `res://...` URI when possible.
    pub fn to_portable_uri(&self, path: &Path) -> String {
        if let Some(root) = self.vfs.project_root() {
            if let Ok(canon) = std::fs::canonicalize(path) {
                if let Ok(rel) = canon.strip_prefix(root) {
                    let s = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().to_string())
                        .collect::<Vec<_>>()
                        .join("/");
                    return format!("res://{s}");
                }
            }
        }
        path.display().to_string()
    }
}

pub fn find_ancestor_project_root(start: &Path) -> Option<PathBuf> {
    let abs = if start.is_absolute() {
        start.to_path_buf()
    } else {
        std::fs::canonicalize(start)
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(start)))
            .unwrap_or_else(|_| start.to_path_buf())
    };
    let mut cur = if abs.is_file() || (!abs.exists() && abs.extension().is_some()) {
        abs.parent()?.to_path_buf()
    } else {
        abs
    };
    for _ in 0..16 {
        if cur.join(PROJECT_MANIFEST_FILENAME).is_file() {
            return Some(cur);
        }
        if !cur.pop() {
            break;
        }
    }
    None
}
