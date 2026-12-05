//! GDExtension-inspired C-ABI Native Extension loader for closed-source SplaX games.
//! Scans `<project_root>/<paths.plugins>/<os>-<arch>/` for shared libraries exporting the
//! exact 6-symbol C-ABI defined in `native/plugin_capi/splax_plugin_capi.h`:
//!   - `splax_plugin_abi_version() -> u32`
//!   - `splax_plugin_describe(*mut SplaxPluginInfo) -> i32`
//!   - `splax_plugin_init(*const SplaxHostApi, *const c_char) -> i32`
//!   - `splax_plugin_tick(f32, u32)`
//!   - `splax_plugin_on_event(*const c_char, *const c_char)`
//!   - `splax_plugin_shutdown()`

use engine_ecs::plugin::NativeExtensionHost;
#[cfg(feature = "native-plugins")]
use std::ffi::CStr;
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub const SPLAX_PLUGIN_ABI_VERSION: u32 = 2;

#[derive(Clone, Debug)]
pub enum NativeRenderExtCmd {
    RegisterRenderGraph { ron_spec: String },
    SetRenderParam { graph: String, buffer: String, values: Vec<f32> },
    UploadTextureRgba8 { slot: String, width: u32, height: u32, rgba: Vec<u8> },
    PatchSplatSlice { entity_id: u64, offset: u32, raw_splat_bytes: Vec<u8> },
}

#[repr(C)]
pub struct SplaxPluginInfo {
    pub abi_version: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub author: *const c_char,
}

#[repr(C)]
pub struct SplaxHostApi {
    pub abi_version: u32,
    pub log_info: extern "C" fn(*const c_char),
    pub log_warn: extern "C" fn(*const c_char),
    pub log_error: extern "C" fn(*const c_char),
    pub emit_bus_event: extern "C" fn(*const c_char, *const c_char) -> i32,
    pub register_render_graph: extern "C" fn(*const c_char) -> i32,
    pub set_render_param: extern "C" fn(*const c_char, *const c_char, *const f32, u32) -> i32,
    pub upload_texture_rgba8: extern "C" fn(*const c_char, u32, u32, *const u8, u32) -> i32,
    pub patch_splat_slice: extern "C" fn(u64, u32, *const std::ffi::c_void, u32) -> i32,
}

#[cfg(feature = "native-plugins")]
type AbiVersionFn = unsafe extern "C" fn() -> u32;
#[cfg(feature = "native-plugins")]
type DescribeFn = unsafe extern "C" fn(*mut SplaxPluginInfo) -> i32;
#[cfg(feature = "native-plugins")]
type InitFn = unsafe extern "C" fn(*const SplaxHostApi, *const c_char) -> i32;
type TickFn = unsafe extern "C" fn(f32, u32);
type OnEventFn = unsafe extern "C" fn(*const c_char, *const c_char);
type ShutdownFn = unsafe extern "C" fn();

fn bus_event_queue() -> &'static Mutex<Vec<(String, String)>> {
    static QUEUE: OnceLock<Mutex<Vec<(String, String)>>> = OnceLock::new();
    QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

fn render_ext_cmd_queue() -> &'static Mutex<Vec<NativeRenderExtCmd>> {
    static QUEUE: OnceLock<Mutex<Vec<NativeRenderExtCmd>>> = OnceLock::new();
    QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn drain_render_ext_cmds() -> Vec<NativeRenderExtCmd> {
    if let Ok(mut q) = render_ext_cmd_queue().lock() {
        std::mem::take(&mut *q)
    } else {
        Vec::new()
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_register_render_graph(ron_spec: *const c_char) -> i32 {
    if ron_spec.is_null() {
        return -1;
    }
    let Ok(s) = unsafe { CStr::from_ptr(ron_spec) }.to_str() else {
        return -1;
    };
    if let Ok(mut q) = render_ext_cmd_queue().lock() {
        q.push(NativeRenderExtCmd::RegisterRenderGraph {
            ron_spec: s.to_string(),
        });
        0
    } else {
        -2
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_set_render_param(
    graph: *const c_char,
    buffer: *const c_char,
    values: *const f32,
    count: u32,
) -> i32 {
    if graph.is_null() || buffer.is_null() || (count > 0 && values.is_null()) {
        return -1;
    }
    let (Ok(g), Ok(b)) = (
        unsafe { CStr::from_ptr(graph) }.to_str(),
        unsafe { CStr::from_ptr(buffer) }.to_str(),
    ) else {
        return -1;
    };
    let n = (count as usize).min(1024);
    let vals = if n == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(values, n) }.to_vec()
    };
    if let Ok(mut q) = render_ext_cmd_queue().lock() {
        q.push(NativeRenderExtCmd::SetRenderParam {
            graph: g.to_string(),
            buffer: b.to_string(),
            values: vals,
        });
        0
    } else {
        -2
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_upload_texture_rgba8(
    slot: *const c_char,
    width: u32,
    height: u32,
    rgba_ptr: *const u8,
    byte_len: u32,
) -> i32 {
    if slot.is_null() || rgba_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let Ok(s) = unsafe { CStr::from_ptr(slot) }.to_str() else {
        return -1;
    };
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if (byte_len as usize) < expected || expected > 64 * 1024 * 1024 {
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(rgba_ptr, expected) }.to_vec();
    if let Ok(mut q) = render_ext_cmd_queue().lock() {
        q.push(NativeRenderExtCmd::UploadTextureRgba8 {
            slot: s.to_string(),
            width,
            height,
            rgba: bytes,
        });
        0
    } else {
        -2
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_patch_splat_slice(
    entity_id: u64,
    offset: u32,
    splat64_ptr: *const std::ffi::c_void,
    splat_count: u32,
) -> i32 {
    if splat64_ptr.is_null() && splat_count > 0 {
        return -1;
    }
    let capped = (splat_count as usize).min(engine_gpu::splat_pool::MAX_CPU_SPLAT_PATCH_PER_FRAME);
    let byte_len = capped * std::mem::size_of::<engine_splat::types::SplatGpu>();
    let bytes = if byte_len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(splat64_ptr as *const u8, byte_len) }.to_vec()
    };
    if let Ok(mut q) = render_ext_cmd_queue().lock() {
        q.push(NativeRenderExtCmd::PatchSplatSlice {
            entity_id,
            offset,
            raw_splat_bytes: bytes,
        });
        0
    } else {
        -2
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_log_info(msg: *const c_char) {
    if !msg.is_null() {
        if let Ok(s) = unsafe { CStr::from_ptr(msg) }.to_str() {
            log::info!("[native-plugin] {s}");
        }
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_log_warn(msg: *const c_char) {
    if !msg.is_null() {
        if let Ok(s) = unsafe { CStr::from_ptr(msg) }.to_str() {
            log::warn!("[native-plugin] {s}");
        }
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_log_error(msg: *const c_char) {
    if !msg.is_null() {
        if let Ok(s) = unsafe { CStr::from_ptr(msg) }.to_str() {
            log::error!("[native-plugin] {s}");
        }
    }
}

#[cfg(feature = "native-plugins")]
extern "C" fn host_emit_bus_event(topic: *const c_char, json_payload: *const c_char) -> i32 {
    if topic.is_null() {
        return -1;
    }
    let Ok(topic_str) = unsafe { CStr::from_ptr(topic) }.to_str() else {
        return -1;
    };
    let payload_str = if json_payload.is_null() {
        "{}".to_string()
    } else {
        unsafe { CStr::from_ptr(json_payload) }
            .to_string_lossy()
            .into_owned()
    };
    if let Ok(mut q) = bus_event_queue().lock() {
        q.push((topic_str.to_string(), payload_str));
        0
    } else {
        -2
    }
}

struct LoadedNativePlugin {
    name: String,
    version: String,
    author: String,
    _path: PathBuf,
    tick_fn: Option<TickFn>,
    on_event_fn: Option<OnEventFn>,
    shutdown_fn: Option<ShutdownFn>,
    // Kept alive as long as the function pointers above exist (dropped last!).
    #[cfg(feature = "native-plugins")]
    _lib: libloading::Library,
}

/// Manages dynamically loaded C-ABI native extensions for a closed-source project.
#[derive(Default)]
pub struct NativePluginHost {
    plugins: Vec<LoadedNativePlugin>,
}

impl NativePluginHost {
    pub fn new() -> Self {
        Self {
            plugins: Vec::new(),
        }
    }

    pub fn platform_subdir() -> String {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        format!("{os}-{arch}")
    }

    fn shared_lib_ext() -> &'static str {
        if cfg!(target_os = "windows") {
            "dll"
        } else if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        }
    }

    /// Scan `<project_root>/<plugins_dir>/<os>-<arch>/` (and fallback `<plugins_dir>/`) for native extensions.
    pub fn scan_and_load(&mut self, project_root: &Path, plugins_dir: &str) -> Vec<String> {
        let mut loaded = Vec::new();
        let base = project_root.join(plugins_dir);
        let candidates = [base.join(Self::platform_subdir()), base];
        let ext = Self::shared_lib_ext();

        for dir in candidates {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let matches_ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|e| e.eq_ignore_ascii_case(ext))
                    .unwrap_or(false);
                if !matches_ext {
                    continue;
                }
                // Skip known audio middleware DLL (loaded directly by engine-audio)
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    if stem.to_ascii_lowercase().contains("splax_wwise") {
                        continue;
                    }
                }
                if let Ok(name) = self.load_library(&path, project_root) {
                    loaded.push(name);
                }
            }
        }
        loaded
    }

    #[cfg(not(feature = "native-plugins"))]
    pub fn load_library(&mut self, _path: &Path, _project_root: &Path) -> Result<String, String> {
        Err("Native C-ABI plugins are disabled in this target build".to_string())
    }

    #[cfg(feature = "native-plugins")]
    pub fn load_library(&mut self, path: &Path, project_root: &Path) -> Result<String, String> {
        let lib = unsafe { libloading::Library::new(path) }
            .map_err(|e| format!("Failed to load native plugin '{}': {e}", path.display()))?;

        let abi_fn: libloading::Symbol<AbiVersionFn> = unsafe { lib.get(b"splax_plugin_abi_version") }
            .map_err(|e| {
                format!(
                    "Native plugin '{}' missing `splax_plugin_abi_version`: {e}",
                    path.display()
                )
            })?;
        let abi = unsafe { abi_fn() };
        if abi != 1 && abi != SPLAX_PLUGIN_ABI_VERSION {
            return Err(format!(
                "Native plugin '{}' ABI mismatch: expected 1 or {}, got {}",
                path.display(),
                SPLAX_PLUGIN_ABI_VERSION,
                abi
            ));
        }

        let describe_fn: libloading::Symbol<DescribeFn> = unsafe { lib.get(b"splax_plugin_describe") }
            .map_err(|e| {
                format!(
                    "Native plugin '{}' missing `splax_plugin_describe`: {e}",
                    path.display()
                )
            })?;
        let mut info = SplaxPluginInfo {
            abi_version: 0,
            name: std::ptr::null(),
            version: std::ptr::null(),
            author: std::ptr::null(),
        };
        let rc = unsafe { describe_fn(&mut info) };
        if rc != 0 {
            return Err(format!(
                "Native plugin '{}' splax_plugin_describe failed with code {rc}",
                path.display()
            ));
        }

        let name = if !info.name.is_null() {
            unsafe { CStr::from_ptr(info.name) }
                .to_string_lossy()
                .into_owned()
        } else {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unnamed_plugin")
                .to_string()
        };
        let version = if !info.version.is_null() {
            unsafe { CStr::from_ptr(info.version) }
                .to_string_lossy()
                .into_owned()
        } else {
            "0.0.0".to_string()
        };
        let author = if !info.author.is_null() {
            unsafe { CStr::from_ptr(info.author) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };

        let init_fn: libloading::Symbol<InitFn> =
            unsafe { lib.get(b"splax_plugin_init") }.map_err(|e| {
                format!(
                    "Native plugin '{}' missing `splax_plugin_init`: {e}",
                    path.display()
                )
            })?;
        let tick_fn: Option<TickFn> = unsafe { lib.get::<TickFn>(b"splax_plugin_tick") }
            .ok()
            .map(|s| *s);
        let on_event_fn: Option<OnEventFn> = unsafe { lib.get::<OnEventFn>(b"splax_plugin_on_event") }
            .ok()
            .map(|s| *s);
        let shutdown_fn: Option<ShutdownFn> =
            unsafe { lib.get::<ShutdownFn>(b"splax_plugin_shutdown") }
                .ok()
                .map(|s| *s);

        static STATIC_HOST_API: SplaxHostApi = SplaxHostApi {
            abi_version: SPLAX_PLUGIN_ABI_VERSION,
            log_info: host_log_info,
            log_warn: host_log_warn,
            log_error: host_log_error,
            emit_bus_event: host_emit_bus_event,
            register_render_graph: host_register_render_graph,
            set_render_param: host_set_render_param,
            upload_texture_rgba8: host_upload_texture_rgba8,
            patch_splat_slice: host_patch_splat_slice,
        };
        let root_cstr = CString::new(project_root.to_string_lossy().as_ref())
            .unwrap_or_else(|_| CString::new("").unwrap());
        let init_rc = unsafe { init_fn(&STATIC_HOST_API, root_cstr.as_ptr()) };
        if init_rc != 0 {
            return Err(format!(
                "Native plugin '{name}' splax_plugin_init failed with code {init_rc}"
            ));
        }

        log::info!(
            "Loaded native C-ABI plugin '{name}' v{version} ({author}) from {}",
            path.display()
        );
        self.plugins.push(LoadedNativePlugin {
            name: name.clone(),
            version,
            author,
            _path: path.to_path_buf(),
            tick_fn,
            on_event_fn,
            shutdown_fn,
            _lib: lib,
        });
        Ok(name)
    }

    pub fn loaded_summaries(&self) -> Vec<(String, String, String)> {
        self.plugins
            .iter()
            .map(|p| (p.name.clone(), p.version.clone(), p.author.clone()))
            .collect()
    }

    pub fn unload_all(&mut self) {
        for p in self.plugins.drain(..) {
            if let Some(shutdown) = p.shutdown_fn {
                unsafe { shutdown() };
            }
        }
    }
}

impl NativeExtensionHost for NativePluginHost {
    fn loaded_plugin_names(&self) -> Vec<String> {
        self.plugins.iter().map(|p| p.name.clone()).collect()
    }

    fn tick_all(&mut self, dt_seconds: f32, is_playing: bool) {
        let playing_flag = if is_playing { 1u32 } else { 0u32 };
        for p in &self.plugins {
            if let Some(tick) = p.tick_fn {
                unsafe { tick(dt_seconds, playing_flag) };
            }
        }
    }

    fn dispatch_event(&self, topic: &str, json_payload: &str) {
        if self.plugins.is_empty() {
            return;
        }
        let Ok(topic_c) = CString::new(topic) else {
            return;
        };
        let Ok(payload_c) = CString::new(json_payload) else {
            return;
        };
        for p in &self.plugins {
            if let Some(on_ev) = p.on_event_fn {
                unsafe { on_ev(topic_c.as_ptr(), payload_c.as_ptr()) };
            }
        }
    }

    fn drain_emitted_bus_events(&mut self) -> Vec<(String, String)> {
        if let Ok(mut q) = bus_event_queue().lock() {
            std::mem::take(&mut *q)
        } else {
            Vec::new()
        }
    }
}

impl Drop for NativePluginHost {
    fn drop(&mut self) {
        self.unload_all();
    }
}
