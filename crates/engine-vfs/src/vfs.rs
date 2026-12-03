use crate::manifest::{PROJECT_MANIFEST_FILENAME, ProjectManifest};
use crate::pak::{ClawPakArchive, normalize_rel_path};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Unified Virtual File System bridging Dev (`DirVfs`) and Shipping (`ClawPakVfs`) closed-source runtimes.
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
    /// Optional native filesystem path for Dev-mode tools (returns `None` when inside `.clawpak`).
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

/// Shipping read-only `.clawpak` VFS for closed-source `claw-player` game distribution.
pub struct ClawPakVfs {
    archive: ClawPakArchive,
    user_root: PathBuf,
}

impl ClawPakVfs {
    pub fn open(pak_path: &Path, user_root: PathBuf) -> Result<Self, String> {
        let archive = ClawPakArchive::open_file(pak_path)?;
        Ok(Self { archive, user_root })
    }

    pub fn from_archive(archive: ClawPakArchive, user_root: PathBuf) -> Self {
        Self { archive, user_root }
    }
}

impl Vfs for ClawPakVfs {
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
        self.archive.read_bytes(uri)
    }

    fn exists_res(&self, uri: &str) -> bool {
        self.archive.exists(uri)
    }

    fn list_res_dir(&self, uri_dir: &str) -> Vec<String> {
        self.archive.list_prefix(uri_dir)
    }

    fn resolve_native_path(&self, _uri: &str) -> Option<PathBuf> {
        None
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
    /// Compute deterministic per-game sandbox save directory under OS local data / temp fallback.
    pub fn default_user_data_dir(project_name: &str) -> PathBuf {
        let slug: String = project_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let slug = if slug.is_empty() {
            "CodeClawGame".to_string()
        } else {
            slug
        };
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("XDG_DATA_HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("CodeClawData"));
        base.join("CodeClawGames").join(slug)
    }

    /// Open a development game project directory containing `claw.project.ron`.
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

    /// Open a packed shipping `.clawpak` archive (reads `res://claw.project.ron` inside archive in a single pass).
    pub fn open_pak(pak_path: &Path) -> Result<Self, String> {
        let archive = ClawPakArchive::open_file(pak_path)?;
        let manifest = if archive.exists(PROJECT_MANIFEST_FILENAME) {
            let bytes = archive.read_bytes(PROJECT_MANIFEST_FILENAME)?;
            let txt = String::from_utf8(bytes)
                .map_err(|e| format!("Invalid UTF-8 in {PROJECT_MANIFEST_FILENAME}: {e}"))?;
            ProjectManifest::from_str_auto(&txt, Path::new(PROJECT_MANIFEST_FILENAME))?
        } else {
            ProjectManifest::default()
        };
        let user_dir = Self::default_user_data_dir(&manifest.name);
        let vfs = Arc::new(ClawPakVfs::from_archive(archive, user_dir));
        Ok(Self {
            manifest,
            vfs,
            pak_path: Some(pak_path.to_path_buf()),
        })
    }

    /// Discover project context using closed-source launch precedence:
    /// 1. Explicit `.clawpak` or project directory or file inside a project directory
    /// 2. Sibling `game.clawpak` next to executable
    /// 3. Sibling `claw.project.ron` next to executable or in CWD
    /// 4. Fallback `DirVfs` at CWD with default `ProjectManifest`.
    pub fn discover(explicit: Option<&Path>) -> Result<Self, String> {
        if let Some(p) = explicit {
            if p.extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("clawpak"))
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
            // Walk up ancestors from a scene file to find nearest `claw.project.ron`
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
            if let Some(exe_dir) = exe.parent() {
                let sibling_pak = exe_dir.join("game.clawpak");
                if sibling_pak.is_file() {
                    return Self::open_pak(&sibling_pak);
                }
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
    let mut cur = if start.is_file() {
        start.parent()?.to_path_buf()
    } else {
        start.to_path_buf()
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
