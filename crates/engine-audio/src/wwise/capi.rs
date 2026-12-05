use crate::types::AudioTransform3D;
#[cfg(not(target_arch = "wasm32"))]
use libloading::{Library, Symbol};
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};

/// Expected C-ABI contract version shared with `native/wwise_capi/splax_wwise_capi.h`.
pub const SPLAX_WWISE_ABI_VERSION: u32 = 1;

/// C-compatible Wwise callback notification polled from `splax_wwise` each frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SplaxWwiseCallbackEvent {
    /// 1 = EndOfEvent, 2 = Marker, 3 = MusicSyncBeat, 4 = MusicSyncBar
    pub kind: u32,
    pub playing_id: u32,
    pub game_obj_id: u64,
    pub marker_hash: u32,
}

/// C-compatible Spatial Audio Room descriptor (`AK::SpatialAudio::SetRoom`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SplaxWwiseRoomParams {
    pub room_id: u64,
    pub aux_bus_id: u32,
    pub reverb_level: f32,
    pub wall_occlusion: f32,
    pub front: [f32; 3],
    pub up: [f32; 3],
    pub keep_registered: u32,
}

/// C-compatible Spatial Audio Portal descriptor (`AK::SpatialAudio::SetPortal`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SplaxWwisePortalParams {
    pub portal_id: u64,
    pub front_room_id: u64,
    pub back_room_id: u64,
    pub center: [f32; 3],
    pub front: [f32; 3],
    pub up: [f32; 3],
    pub extent: [f32; 3],
    pub enabled: u32,
}

#[cfg(not(target_arch = "wasm32"))]
type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnInit = unsafe extern "C" fn(
    base_path_utf8: *const c_char,
    enable_comm_profiler: u32,
    comm_port: u16,
) -> i32;
type FnTerm = unsafe extern "C" fn();
type FnRenderAudio = unsafe extern "C" fn() -> i32;
type FnSetBasePath = unsafe extern "C" fn(base_path_utf8: *const c_char) -> i32;
type FnLoadBank = unsafe extern "C" fn(bank_name_utf8: *const c_char, out_bank_id: *mut u32) -> i32;
type FnUnloadBank = unsafe extern "C" fn(bank_name_utf8: *const c_char) -> i32;
type FnRegisterGameObj = unsafe extern "C" fn(game_obj_id: u64, name_utf8: *const c_char) -> i32;
type FnUnregisterGameObj = unsafe extern "C" fn(game_obj_id: u64) -> i32;
type FnSetDefaultListeners = unsafe extern "C" fn(listener_ids: *const u64, count: u32) -> i32;
type FnSetPosition = unsafe extern "C" fn(
    game_obj_id: u64,
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    fwd_x: f32,
    fwd_y: f32,
    fwd_z: f32,
    up_x: f32,
    up_y: f32,
    up_z: f32,
) -> i32;
type FnPostEvent = unsafe extern "C" fn(event_name_utf8: *const c_char, game_obj_id: u64) -> u32;
type FnStopPlayingId = unsafe extern "C" fn(playing_id: u32, transition_ms: i32);
type FnStopAll = unsafe extern "C" fn(game_obj_id: u64);
type FnSetRtpcValue = unsafe extern "C" fn(
    rtpc_name_utf8: *const c_char,
    value: f32,
    game_obj_id: u64,
    interp_ms: i32,
) -> i32;
type FnSetSwitch = unsafe extern "C" fn(
    group_utf8: *const c_char,
    state_utf8: *const c_char,
    game_obj_id: u64,
) -> i32;
type FnSetState = unsafe extern "C" fn(group_utf8: *const c_char, state_utf8: *const c_char) -> i32;
type FnPostTrigger = unsafe extern "C" fn(trigger_utf8: *const c_char, game_obj_id: u64) -> i32;
type FnSetObstructionOcclusion = unsafe extern "C" fn(
    emitter_id: u64,
    listener_id: u64,
    obstruction: f32,
    occlusion: f32,
) -> i32;
type FnSetRoom = unsafe extern "C" fn(params: *const SplaxWwiseRoomParams) -> i32;
type FnRemoveRoom = unsafe extern "C" fn(room_id: u64) -> i32;
type FnSetPortal = unsafe extern "C" fn(params: *const SplaxWwisePortalParams) -> i32;
type FnRemovePortal = unsafe extern "C" fn(portal_id: u64) -> i32;
type FnSetGameObjInRoom = unsafe extern "C" fn(game_obj_id: u64, room_id: u64) -> i32;
type FnSetGeometry = unsafe extern "C" fn(
    geom_id: u64,
    vertices_xyz: *const f32,
    vertex_count: u32,
    triangles_u16: *const u16,
    triangle_count: u32,
    transmission_loss: f32,
) -> i32;
type FnPollCallbacks =
    unsafe extern "C" fn(out_events: *mut SplaxWwiseCallbackEvent, max_count: u32) -> u32;

struct WwiseVTable {
    init: FnInit,
    term: FnTerm,
    render_audio: FnRenderAudio,
    set_base_path: FnSetBasePath,
    load_bank: FnLoadBank,
    unload_bank: FnUnloadBank,
    register_game_obj: FnRegisterGameObj,
    unregister_game_obj: FnUnregisterGameObj,
    set_default_listeners: FnSetDefaultListeners,
    set_position: FnSetPosition,
    post_event: FnPostEvent,
    stop_playing_id: FnStopPlayingId,
    stop_all: FnStopAll,
    set_rtpc_value: FnSetRtpcValue,
    set_switch: FnSetSwitch,
    set_state: FnSetState,
    post_trigger: FnPostTrigger,
    set_obstruction_occlusion: FnSetObstructionOcclusion,
    set_room: Option<FnSetRoom>,
    remove_room: Option<FnRemoveRoom>,
    set_portal: Option<FnSetPortal>,
    remove_portal: Option<FnRemovePortal>,
    set_game_obj_in_room: Option<FnSetGameObjInRoom>,
    set_geometry: Option<FnSetGeometry>,
    poll_callbacks: Option<FnPollCallbacks>,
}

/// Safe Rust wrapper around the dynamically loaded `splax_wwise` C-ABI shared library.
pub struct WwiseDynamicBridge {
    /// Kept alive for the full lifetime of `vtable` function pointers; dropped AFTER `term()`.
    #[cfg(not(target_arch = "wasm32"))]
    _lib: Library,
    vtable: WwiseVTable,
    pub library_path: PathBuf,
    pub initialized: bool,
    pub profiler_active: bool,
}

// All Wwise C-ABI calls are serialized through `&mut WwiseDynamicBridge` (owned by `AudioEngine`).
unsafe impl Send for WwiseDynamicBridge {}

impl WwiseDynamicBridge {
    /// Platform-standard filename for the compiled Wwise C-ABI bridge.
    pub fn default_library_filename() -> &'static str {
        #[cfg(target_os = "windows")]
        {
            "splax_wwise.dll"
        }
        #[cfg(target_os = "macos")]
        {
            "libsplax_wwise.dylib"
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            "libsplax_wwise.so"
        }
    }

    /// Search `SPLAX_WWISE_BRIDGE_PATH`, executable directory, and current working directory.
    pub fn discover_library_path() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("SPLAX_WWISE_BRIDGE_PATH") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                return Some(p);
            }
        }
        let fname = Self::default_library_filename();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let cand = dir.join(fname);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        let cwd_cand = PathBuf::from(fname);
        if cwd_cand.is_file() {
            return Some(cwd_cand);
        }
        None
    }

    /// Dynamically load and validate the `splax_wwise` shared library via `libloading`.
    #[cfg(target_arch = "wasm32")]
    pub fn load(_path: &Path) -> Result<Self, String> {
        Err("Wwise dynamic C-ABI bridge is unavailable on WebAssembly (use Web Audio native mixer)".to_string())
    }

    /// Dynamically load and validate the `splax_wwise` shared library via `libloading`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &Path) -> Result<Self, String> {
        let lib = unsafe { Library::new(path) }
            .map_err(|e| format!("Failed to load Wwise bridge '{}': {e}", path.display()))?;

        let abi_ver = unsafe {
            let sym: Symbol<FnAbiVersion> = lib
                .get(b"splax_wwise_abi_version\0")
                .map_err(|e| format!("Missing symbol splax_wwise_abi_version: {e}"))?;
            sym()
        };
        if abi_ver != SPLAX_WWISE_ABI_VERSION {
            return Err(format!(
                "Wwise bridge ABI mismatch: expected v{SPLAX_WWISE_ABI_VERSION}, got v{abi_ver}"
            ));
        }

        macro_rules! load_req {
            ($name:literal, $ty:ty) => {
                unsafe {
                    let sym: Symbol<$ty> = lib
                        .get($name)
                        .map_err(|e| format!("Missing Wwise bridge symbol {:?}: {e}", $name))?;
                    *sym
                }
            };
        }
        macro_rules! load_opt {
            ($name:literal, $ty:ty) => {
                unsafe { lib.get::<$ty>($name).ok().map(|s| *s) }
            };
        }

        let vtable = WwiseVTable {
            init: load_req!(b"splax_wwise_init\0", FnInit),
            term: load_req!(b"splax_wwise_term\0", FnTerm),
            render_audio: load_req!(b"splax_wwise_render_audio\0", FnRenderAudio),
            set_base_path: load_req!(b"splax_wwise_set_base_path\0", FnSetBasePath),
            load_bank: load_req!(b"splax_wwise_load_bank\0", FnLoadBank),
            unload_bank: load_req!(b"splax_wwise_unload_bank\0", FnUnloadBank),
            register_game_obj: load_req!(b"splax_wwise_register_game_obj\0", FnRegisterGameObj),
            unregister_game_obj: load_req!(b"splax_wwise_unregister_game_obj\0", FnUnregisterGameObj),
            set_default_listeners: load_req!(
                b"splax_wwise_set_default_listeners\0",
                FnSetDefaultListeners
            ),
            set_position: load_req!(b"splax_wwise_set_position\0", FnSetPosition),
            post_event: load_req!(b"splax_wwise_post_event\0", FnPostEvent),
            stop_playing_id: load_req!(b"splax_wwise_stop_playing_id\0", FnStopPlayingId),
            stop_all: load_req!(b"splax_wwise_stop_all\0", FnStopAll),
            set_rtpc_value: load_req!(b"splax_wwise_set_rtpc_value\0", FnSetRtpcValue),
            set_switch: load_req!(b"splax_wwise_set_switch\0", FnSetSwitch),
            set_state: load_req!(b"splax_wwise_set_state\0", FnSetState),
            post_trigger: load_req!(b"splax_wwise_post_trigger\0", FnPostTrigger),
            set_obstruction_occlusion: load_req!(
                b"splax_wwise_set_obstruction_occlusion\0",
                FnSetObstructionOcclusion
            ),
            set_room: load_opt!(b"splax_wwise_set_room\0", FnSetRoom),
            remove_room: load_opt!(b"splax_wwise_remove_room\0", FnRemoveRoom),
            set_portal: load_opt!(b"splax_wwise_set_portal\0", FnSetPortal),
            remove_portal: load_opt!(b"splax_wwise_remove_portal\0", FnRemovePortal),
            set_game_obj_in_room: load_opt!(b"splax_wwise_set_game_obj_in_room\0", FnSetGameObjInRoom),
            set_geometry: load_opt!(b"splax_wwise_set_geometry\0", FnSetGeometry),
            poll_callbacks: load_opt!(b"splax_wwise_poll_callbacks\0", FnPollCallbacks),
        };

        Ok(Self {
            _lib: lib,
            vtable,
            library_path: path.to_path_buf(),
            initialized: false,
            profiler_active: false,
        })
    }

    pub fn init(
        &mut self,
        base_path: &str,
        enable_profiler: bool,
        profiler_port: u16,
    ) -> Result<(), String> {
        if self.initialized {
            return Ok(());
        }
        let c_base = CString::new(base_path).map_err(|_| "base_path contains interior NUL")?;
        let rc = unsafe {
            (self.vtable.init)(
                c_base.as_ptr(),
                u32::from(enable_profiler),
                profiler_port,
            )
        };
        if rc != 0 {
            return Err(format!("splax_wwise_init failed with AKRESULT code {rc}"));
        }
        self.initialized = true;
        self.profiler_active = enable_profiler;
        Ok(())
    }

    pub fn render_audio(&mut self) -> Result<(), String> {
        if !self.initialized {
            return Ok(());
        }
        let rc = unsafe { (self.vtable.render_audio)() };
        if rc != 0 {
            Err(format!("splax_wwise_render_audio failed with code {rc}"))
        } else {
            Ok(())
        }
    }

    pub fn set_base_path(&mut self, base_path: &str) -> Result<(), String> {
        let c_base = CString::new(base_path).map_err(|_| "base_path contains interior NUL")?;
        let rc = unsafe { (self.vtable.set_base_path)(c_base.as_ptr()) };
        if rc != 0 {
            Err(format!("splax_wwise_set_base_path failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn load_bank(&mut self, bank_name: &str) -> Result<u32, String> {
        let c_name = CString::new(bank_name).map_err(|_| "bank_name contains interior NUL")?;
        let mut out_id: u32 = 0;
        let rc = unsafe { (self.vtable.load_bank)(c_name.as_ptr(), &mut out_id) };
        if rc != 0 {
            Err(format!("splax_wwise_load_bank('{bank_name}') failed ({rc})"))
        } else {
            Ok(out_id)
        }
    }

    pub fn unload_bank(&mut self, bank_name: &str) -> Result<(), String> {
        let c_name = CString::new(bank_name).map_err(|_| "bank_name contains interior NUL")?;
        let rc = unsafe { (self.vtable.unload_bank)(c_name.as_ptr()) };
        if rc != 0 {
            Err(format!("splax_wwise_unload_bank('{bank_name}') failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn register_game_obj(&mut self, id: u64, name: &str) -> Result<(), String> {
        let c_name = CString::new(name).unwrap_or_else(|_| CString::new("GameObj").unwrap());
        let rc = unsafe { (self.vtable.register_game_obj)(id, c_name.as_ptr()) };
        if rc != 0 {
            Err(format!("splax_wwise_register_game_obj({id}) failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn unregister_game_obj(&mut self, id: u64) {
        if self.initialized {
            unsafe {
                let _ = (self.vtable.unregister_game_obj)(id);
            }
        }
    }

    pub fn set_default_listeners(&mut self, listeners: &[u64]) -> Result<(), String> {
        let rc = unsafe {
            (self.vtable.set_default_listeners)(listeners.as_ptr(), listeners.len() as u32)
        };
        if rc != 0 {
            Err(format!("splax_wwise_set_default_listeners failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn set_position(&mut self, game_obj_id: u64, transform_rh: AudioTransform3D) {
        if !self.initialized {
            return;
        }
        let (pos, fwd, up) = transform_rh.to_wwise_lh();
        unsafe {
            let _ = (self.vtable.set_position)(
                game_obj_id,
                pos[0],
                pos[1],
                pos[2],
                fwd[0],
                fwd[1],
                fwd[2],
                up[0],
                up[1],
                up[2],
            );
        }
    }

    pub fn post_event(&mut self, event_name: &str, game_obj_id: u64) -> Result<u32, String> {
        let c_ev = CString::new(event_name).map_err(|_| "event_name contains interior NUL")?;
        let playing_id = unsafe { (self.vtable.post_event)(c_ev.as_ptr(), game_obj_id) };
        if playing_id == 0 {
            Err(format!(
                "Wwise PostEvent('{event_name}', {game_obj_id}) returned AK_INVALID_PLAYING_ID"
            ))
        } else {
            Ok(playing_id)
        }
    }

    pub fn stop_playing_id(&mut self, playing_id: u32, transition_ms: i32) {
        if self.initialized {
            unsafe {
                (self.vtable.stop_playing_id)(playing_id, transition_ms.max(0));
            }
        }
    }

    pub fn stop_all(&mut self, game_obj_id: u64) {
        if self.initialized {
            unsafe {
                (self.vtable.stop_all)(game_obj_id);
            }
        }
    }

    pub fn set_rtpc(&mut self, name: &str, value: f32, game_obj_id: u64, interp_ms: i32) -> Result<(), String> {
        let c_name = CString::new(name).map_err(|_| "rtpc name contains interior NUL")?;
        let val = if value.is_finite() { value } else { 0.0 };
        let rc = unsafe {
            (self.vtable.set_rtpc_value)(c_name.as_ptr(), val, game_obj_id, interp_ms.max(0))
        };
        if rc != 0 {
            Err(format!("splax_wwise_set_rtpc_value('{name}') failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn set_switch(&mut self, group: &str, state: &str, game_obj_id: u64) -> Result<(), String> {
        let c_g = CString::new(group).map_err(|_| "switch group contains interior NUL")?;
        let c_s = CString::new(state).map_err(|_| "switch state contains interior NUL")?;
        let rc = unsafe { (self.vtable.set_switch)(c_g.as_ptr(), c_s.as_ptr(), game_obj_id) };
        if rc != 0 {
            Err(format!("splax_wwise_set_switch('{group}', '{state}') failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn set_state(&mut self, group: &str, state: &str) -> Result<(), String> {
        let c_g = CString::new(group).map_err(|_| "state group contains interior NUL")?;
        let c_s = CString::new(state).map_err(|_| "state value contains interior NUL")?;
        let rc = unsafe { (self.vtable.set_state)(c_g.as_ptr(), c_s.as_ptr()) };
        if rc != 0 {
            Err(format!("splax_wwise_set_state('{group}', '{state}') failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn post_trigger(&mut self, trigger: &str, game_obj_id: u64) -> Result<(), String> {
        let c_t = CString::new(trigger).map_err(|_| "trigger contains interior NUL")?;
        let rc = unsafe { (self.vtable.post_trigger)(c_t.as_ptr(), game_obj_id) };
        if rc != 0 {
            Err(format!("splax_wwise_post_trigger('{trigger}') failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn set_obstruction_occlusion(
        &mut self,
        emitter_id: u64,
        listener_id: u64,
        obstruction: f32,
        occlusion: f32,
    ) {
        if !self.initialized {
            return;
        }
        let obs = if obstruction.is_finite() {
            obstruction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let occ = if occlusion.is_finite() {
            occlusion.clamp(0.0, 1.0)
        } else {
            0.0
        };
        unsafe {
            let _ = (self.vtable.set_obstruction_occlusion)(emitter_id, listener_id, obs, occ);
        }
    }

    pub fn set_room(&mut self, params: &SplaxWwiseRoomParams) {
        if self.initialized {
            if let Some(f) = self.vtable.set_room {
                unsafe {
                    let _ = f(params as *const _);
                }
            }
        }
    }

    pub fn remove_room(&mut self, room_id: u64) {
        if self.initialized {
            if let Some(f) = self.vtable.remove_room {
                unsafe {
                    let _ = f(room_id);
                }
            }
        }
    }

    pub fn set_portal(&mut self, params: &SplaxWwisePortalParams) {
        if self.initialized {
            if let Some(f) = self.vtable.set_portal {
                unsafe {
                    let _ = f(params as *const _);
                }
            }
        }
    }

    pub fn remove_portal(&mut self, portal_id: u64) {
        if self.initialized {
            if let Some(f) = self.vtable.remove_portal {
                unsafe {
                    let _ = f(portal_id);
                }
            }
        }
    }

    pub fn set_game_obj_in_room(&mut self, game_obj_id: u64, room_id: u64) {
        if self.initialized {
            if let Some(f) = self.vtable.set_game_obj_in_room {
                unsafe {
                    let _ = f(game_obj_id, room_id);
                }
            }
        }
    }

    pub fn set_geometry(
        &mut self,
        geom_id: u64,
        vertices_xyz: &[f32],
        triangles_u16: &[u16],
        transmission_loss: f32,
    ) {
        if !self.initialized || vertices_xyz.len() < 9 || triangles_u16.len() < 3 {
            return;
        }
        if let Some(f) = self.vtable.set_geometry {
            let v_count = (vertices_xyz.len() / 3) as u32;
            let t_count = (triangles_u16.len() / 3) as u32;
            let tl = if transmission_loss.is_finite() {
                transmission_loss.clamp(0.0, 1.0)
            } else {
                0.5
            };
            unsafe {
                let _ = f(
                    geom_id,
                    vertices_xyz.as_ptr(),
                    v_count,
                    triangles_u16.as_ptr(),
                    t_count,
                    tl,
                );
            }
        }
    }

    pub fn poll_callbacks(&mut self) -> Vec<SplaxWwiseCallbackEvent> {
        if !self.initialized {
            return Vec::new();
        }
        let Some(f) = self.vtable.poll_callbacks else {
            return Vec::new();
        };
        let mut buf = vec![SplaxWwiseCallbackEvent::default(); 32];
        let count = unsafe { f(buf.as_mut_ptr(), buf.len() as u32) } as usize;
        buf.truncate(count.min(buf.len()));
        buf
    }
}

impl Drop for WwiseDynamicBridge {
    fn drop(&mut self) {
        if self.initialized {
            unsafe {
                (self.vtable.term)();
            }
            self.initialized = false;
        }
    }
}
