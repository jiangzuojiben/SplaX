//! `splax-player-web` — Closed-source WebGPU + WebAssembly runtime player for SplaX games.
//!
//! Hard architectural invariants:
//! - ZERO `egui`, ZERO `engine-samples`, ZERO `ureq`, ZERO `tiny_http`, ZERO `libloading`.
//! - 100% async WebGPU initialization via `GpuContext::new_windowed_async` + `wasm_bindgen_futures::spawn_local`.
//! - Pure-memory `.splaxpak` boot (`ProjectContext::from_pak_bytes`) + browser `localStorage` `user://` persistence.
//! - Browser Web Audio autoplay unlock on first user gesture, Web Gamepad API polling, and Touch virtual sticks.

use serde::{Deserialize, Serialize};

/// Boot configuration JSON passed from `boot.js` into `start_web_player`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WebBootConfig {
    #[serde(default)]
    pub free_orbit_camera: bool,
    #[serde(default)]
    pub quality_tier: Option<String>,
    #[serde(default)]
    pub dev_telemetry: bool,
}

#[cfg(target_arch = "wasm32")]
mod web_app {
    use super::WebBootConfig;
    use base64::Engine as _;
    use engine_core::platform::{PlatformKind, PlatformMetrics, RenderQualityTier};
    use engine_core::time::Instant;
    use engine_debug::{LogLevel, global_log_hub, init_global_logger};
    use engine_gpu::context::GpuContext;
    use engine_input::{GamepadButton, TouchPhase};
    use engine_runtime::host::EngineHost;
    use engine_vfs::{MemoryUserStorage, ProjectContext, UserStorage};
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::Arc;
    use wasm_bindgen::prelude::*;
    use winit::application::ApplicationHandler;
    use winit::dpi::PhysicalSize;
    use winit::event::{
        DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
    };
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys};
    use winit::window::{Window, WindowId};

    /// Browser `localStorage`-backed `UserStorage` with an in-memory mirror for fast synchronous reads.
    struct BrowserUserStorage {
        prefix: String,
        mem: MemoryUserStorage,
    }

    impl BrowserUserStorage {
        fn new(game_slug: &str) -> Self {
            let prefix = format!("splax_user::{game_slug}::");
            let mem = MemoryUserStorage::new();
            if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten())
            {
                let len = storage.length().unwrap_or(0);
                let mut map = BTreeMap::new();
                for i in 0..len {
                    if let Ok(Some(key)) = storage.key(i) {
                        if let Some(rel) = key.strip_prefix(&prefix) {
                            if let Ok(Some(b64)) = storage.get_item(&key) {
                                if let Ok(bytes) =
                                    base64::engine::general_purpose::STANDARD.decode(&b64)
                                {
                                    map.insert(rel.to_string(), bytes);
                                }
                            }
                        }
                    }
                }
                mem.hydrate(map);
            }
            Self { prefix, mem }
        }
    }

    impl UserStorage for BrowserUserStorage {
        fn write_bytes(&self, rel: &str, data: &[u8]) -> Result<(), String> {
            self.mem.write_bytes(rel, data)?;
            if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten())
            {
                let key = format!("{}{rel}", self.prefix);
                let b64 = base64::engine::general_purpose::STANDARD.encode(data);
                let _ = storage.set_item(&key, &b64);
            }
            Ok(())
        }

        fn read_bytes(&self, rel: &str) -> Result<Vec<u8>, String> {
            self.mem.read_bytes(rel)
        }

        fn exists(&self, rel: &str) -> bool {
            self.mem.exists(rel)
        }

        fn delete(&self, rel: &str) -> Result<bool, String> {
            let existed = self.mem.delete(rel)?;
            if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten())
            {
                let key = format!("{}{rel}", self.prefix);
                let _ = storage.remove_item(&key);
            }
            Ok(existed)
        }

        fn list(&self, rel_dir: &str) -> Vec<String> {
            self.mem.list(rel_dir)
        }
    }

    fn web_console_sink(level: LogLevel, line: &str) {
        let js = JsValue::from_str(line);
        match level {
            LogLevel::Error => web_sys::console::error_1(&js),
            LogLevel::Warn => web_sys::console::warn_1(&js),
            LogLevel::Info => web_sys::console::log_1(&js),
            LogLevel::Debug | LogLevel::Trace => web_sys::console::debug_1(&js),
        }
    }

    fn set_global_js_prop(key: &str, val: JsValue) {
        let global = js_sys::global();
        let _ = js_sys::Reflect::set(&global, &JsValue::from_str(key), &val);
    }

    fn report_web_error(msg: &str) {
        web_sys::console::error_1(&JsValue::from_str(msg));
        set_global_js_prop("__splaxLastError", JsValue::from_str(msg));
        if let Some(cb) = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("__splaxOnError"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok())
        {
            let _ = cb.call1(&JsValue::NULL, &JsValue::from_str(msg));
        }
    }

    struct ReadyPayload {
        gpu: GpuContext,
        surface: wgpu::Surface<'static>,
        surface_config: wgpu::SurfaceConfiguration,
        host: EngineHost,
        free_orbit_camera: bool,
    }

    enum WebEvent {
        GpuReady(Box<ReadyPayload>),
        InitFailed(String),
    }

    /// Synchronous WASM callback installed at `globalThis.__splaxProbeSpringArm`.
    /// Reads ONLY the independently published `ACTIVE_PROBE_SNAPSHOT` (never re-borrows `&mut EngineHost`),
    /// enforcing the per-frame 16-query quota and automatic expiry outside script hooks.
    #[wasm_bindgen]
    pub fn splax_probe_spring_arm_wasm(
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        max_dist: f32,
        probe_radius: f32,
        collision_mask: u32,
        ignore_json: &str,
    ) -> JsValue {
        let ignore: Vec<u64> = serde_json::from_str(ignore_json).unwrap_or_default();
        match engine_runtime::cinematics_bridge::probe_active_spring_arm_snapshot(
            [ox, oy, oz],
            [dx, dy, dz],
            max_dist,
            probe_radius,
            collision_mask,
            &ignore,
        ) {
            Some(d) if d.is_finite() => JsValue::from_f64(d as f64),
            _ => JsValue::UNDEFINED,
        }
    }

    /// Synchronous WASM callback installed at `globalThis.__splaxSpatialCast` for exact Native-parity
    /// `ctx.world.raycast` and `ctx.world.sphere_cast` against `WorldSpatialCache`.
    #[wasm_bindgen]
    pub fn splax_spatial_cast_wasm(
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        max_dist: f32,
        radius: f32,
        filter_json: &str,
    ) -> JsValue {
        #[derive(serde::Deserialize, Default)]
        struct FilterDto {
            #[serde(default)]
            ignore_entities: Vec<u64>,
            #[serde(default)]
            ignore_subtrees: Vec<u64>,
            #[serde(default)]
            ignore_tags: Vec<String>,
        }
        let f: FilterDto = serde_json::from_str(filter_json).unwrap_or_default();
        match engine_runtime::cinematics_bridge::cast_active_spatial_snapshot_checked(
            [ox, oy, oz],
            [dx, dy, dz],
            max_dist,
            radius,
            &f.ignore_entities,
            &f.ignore_subtrees,
            &f.ignore_tags,
        ) {
            Some(Some((ent, pos, normal, distance))) => {
                let json = serde_json::json!({
                    "available": true,
                    "hit": {
                        "entity": ent,
                        "pos": pos,
                        "normal": normal,
                        "distance": distance,
                    }
                });
                JsValue::from_str(&json.to_string())
            }
            Some(None) => JsValue::from_str(r#"{"available":true,"hit":null}"#),
            None => JsValue::UNDEFINED,
        }
    }

    /// Synchronous WASM callback installed at `globalThis.__splaxResolveSurface` for Native-parity
    /// `ctx.contact.resolve_surface` (chemistry + destructible voxels + terrain water/biome + entity surface).
    #[wasm_bindgen]
    pub fn splax_resolve_surface_wasm(x: f32, y: f32, z: f32, entity_opt: JsValue) -> JsValue {
        let eid = entity_opt
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as u64);
        match engine_runtime::cinematics_bridge::resolve_active_surface_snapshot([x, y, z], eid) {
            Some(mat) => JsValue::from_str(&mat),
            None => JsValue::UNDEFINED,
        }
    }

    /// Synchronous WASM callback installed at `globalThis.__splaxPreviewContact` delegating
    /// `ctx.contact.preview` directly to Rust `ContactMatrixRegistry::resolve` (Curve1D + [0.1, 2.0] clamp + rumble scaling).
    #[wasm_bindgen]
    pub fn splax_preview_contact_wasm(ev_json: &str) -> JsValue {
        match engine_runtime::cinematics_bridge::preview_active_contact_snapshot_json(ev_json) {
            Some(json) => JsValue::from_str(&json),
            None => JsValue::UNDEFINED,
        }
    }

    struct WebPlayerApp {
        canvas_id: String,
        pak_bytes: Option<Vec<u8>>,
        boot: WebBootConfig,
        proxy: EventLoopProxy<WebEvent>,
        window: Option<Arc<Window>>,
        ready: Option<ReadyPayload>,
        audio_unlocked: bool,
        pointer_lock_active: Rc<Cell<bool>>,
        window_focused: bool,
        swallow_capture_release: Option<MouseButton>,
        needs_silent_cursor_resync: bool,
        _pointer_lock_closures: Vec<Closure<dyn FnMut()>>,
        lmb: bool,
        rmb: bool,
        last_cursor: Option<(f64, f64)>,
        last_frame: Instant,
        rendered_frames: u64,
    }

    impl WebPlayerApp {
        fn publish_telemetry(&self) {
            let Some(ref st) = self.ready else {
                return;
            };
            let world = st.host.active_world();
            let obj = js_sys::Object::new();
            let _ = js_sys::Reflect::set(&obj, &"ready".into(), &JsValue::TRUE);
            let _ = js_sys::Reflect::set(
                &obj,
                &"frames".into(),
                &JsValue::from_f64(self.rendered_frames as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"fps".into(),
                &JsValue::from_f64(st.host.fps_smooth as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"width".into(),
                &JsValue::from_f64(st.surface_config.width as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"height".into(),
                &JsValue::from_f64(st.surface_config.height as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"scene".into(),
                &JsValue::from_str(&world.meta.name),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"entities".into(),
                &JsValue::from_f64(world.entity_ids().len() as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"splats".into(),
                &JsValue::from_f64(st.host.pool.splat_count as f64),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"backend".into(),
                &JsValue::from_str(&format!("{:?}", st.gpu.adapter.get_info().backend)),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"scriptBackend".into(),
                &JsValue::from_str(&format!("{:?}", st.host.scripts.backend_kind())),
            );
            let _ = js_sys::Reflect::set(
                &obj,
                &"audioUnlocked".into(),
                &JsValue::from_bool(self.audio_unlocked),
            );
            set_global_js_prop("__splaxTelemetry", obj.into());
            if let Some(el) = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("hud-badge"))
            {
                el.set_text_content(Some(&format!(
                    "SplaX {:?} · {} · {} entities · {} splats · {}f · {:.0} FPS",
                    st.gpu.adapter.get_info().backend,
                    world.meta.name,
                    world.entity_ids().len(),
                    st.host.pool.splat_count,
                    self.rendered_frames,
                    st.host.fps_smooth
                )));
            }
        }

        fn poll_web_gamepads(host: &mut EngineHost) {
            let Some(nav) = web_sys::window().map(|w| w.navigator()) else {
                return;
            };
            let Ok(list) = nav.get_gamepads() else {
                return;
            };
            let count = (list.length() as usize).min(host.enhanced_input.raw.gamepads.len());
            for i in 0..count {
                let Ok(val) = js_sys::Reflect::get_u32(&list, i as u32) else {
                    continue;
                };
                if val.is_null() || val.is_undefined() {
                    host.enhanced_input.raw.gamepads[i].connected = false;
                    continue;
                }
                let Ok(gp) = val.dyn_into::<web_sys::Gamepad>() else {
                    continue;
                };
                let st = &mut host.enhanced_input.raw.gamepads[i];
                st.connected = gp.connected();
                st.name = gp.id();
                st.buttons.clear();
                let axes = gp.axes();
                let ax = |idx: u32| -> f32 {
                    axes.get(idx).as_f64().map(|v| v as f32).unwrap_or(0.0)
                };
                st.left_stick = [ax(0), -ax(1)];
                st.right_stick = [ax(2), -ax(3)];
                let btns = gp.buttons();
                let is_pressed = |idx: u32| -> bool {
                    btns.get(idx)
                        .dyn_into::<web_sys::GamepadButton>()
                        .map(|b| b.pressed())
                        .unwrap_or(false)
                };
                let trigger_val = |idx: u32| -> f32 {
                    btns.get(idx)
                        .dyn_into::<web_sys::GamepadButton>()
                        .map(|b| b.value() as f32)
                        .unwrap_or(0.0)
                };
                st.left_trigger = trigger_val(6);
                st.right_trigger = trigger_val(7);
                let mapping = [
                    (0u32, GamepadButton::South),
                    (1, GamepadButton::East),
                    (2, GamepadButton::West),
                    (3, GamepadButton::North),
                    (4, GamepadButton::LeftShoulder),
                    (5, GamepadButton::RightShoulder),
                    (8, GamepadButton::Select),
                    (9, GamepadButton::Start),
                    (10, GamepadButton::LeftStick),
                    (11, GamepadButton::RightStick),
                    (12, GamepadButton::DpadUp),
                    (13, GamepadButton::DpadDown),
                    (14, GamepadButton::DpadLeft),
                    (15, GamepadButton::DpadRight),
                ];
                for (idx, btn) in mapping {
                    if is_pressed(idx) {
                        st.buttons.insert(btn);
                    }
                }
            }
        }

        fn sync_canvas_size(&mut self) {
            let Some(window) = self.window.as_ref() else {
                return;
            };
            let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
                return;
            };
            let Some(el) = doc.get_element_by_id(&self.canvas_id) else {
                return;
            };
            let dpr = web_sys::window()
                .map(|w| w.device_pixel_ratio())
                .unwrap_or(1.0)
                .clamp(1.0, 2.0);
            let rect = el.get_bounding_client_rect();
            let w = ((rect.width() * dpr).round() as u32).clamp(64, 4096);
            let h = ((rect.height() * dpr).round() as u32).clamp(64, 4096);
            if let Some(ref mut st) = self.ready {
                if st.surface_config.width != w || st.surface_config.height != h {
                    st.surface_config.width = w;
                    st.surface_config.height = h;
                    st.surface.configure(&st.gpu.device, &st.surface_config);
                    let _ = window.request_inner_size(PhysicalSize::new(w, h));
                }
            }
        }

        fn sync_web_video_elements(
            host: &mut EngineHost,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
        ) {
            use engine_core::render_ext::DynamicTextureFormat;
            use wasm_bindgen::JsCast;

            let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
                return;
            };
            let targets = host.active_web_video_targets();
            if targets.is_empty() {
                return;
            }
            let pool = host.renderer.dynamic_textures_mut();
            for (slot, elem_id) in targets {
                let Some(el) = doc.get_element_by_id(&elem_id) else {
                    continue;
                };
                let Ok(video) = el.dyn_into::<web_sys::HtmlVideoElement>() else {
                    continue;
                };
                if video.ready_state() < 2 {
                    continue;
                }
                let w = video.video_width().max(1);
                let h = video.video_height().max(1);
                let Ok(entry) = pool.ensure_slot(
                    device,
                    &slot,
                    w,
                    h,
                    DynamicTextureFormat::Rgba8UnormSrgb,
                ) else {
                    continue;
                };
                #[cfg(target_arch = "wasm32")]
                queue.copy_external_image_to_texture(
                    &wgpu::CopyExternalImageSourceInfo {
                        source: wgpu::ExternalImageSource::HTMLVideoElement(video),
                        origin: wgpu::Origin2d::ZERO,
                        flip_y: false,
                    },
                    wgpu::CopyExternalImageDestInfo {
                        texture: &entry.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                        color_space: wgpu::PredefinedColorSpace::Srgb,
                        premultiplied_alpha: false,
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                pool.mark_content_dirty(&slot);
            }
        }

        fn unlock_audio_if_needed(&mut self) {
            if !self.audio_unlocked {
                if let Some(ref mut st) = self.ready {
                    st.host.resume_audio();
                    self.audio_unlocked = true;
                }
            }
        }

        fn render_frame(&mut self) {
            self.sync_canvas_size();
            let Some(ref mut st) = self.ready else {
                return;
            };
            let now = Instant::now();
            let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.1);
            self.last_frame = now;

            Self::poll_web_gamepads(&mut st.host);
            Self::sync_web_video_elements(&mut st.host, &st.gpu.device, &st.gpu.queue);

            // Reconcile effective browser Pointer Lock state & release stale/late locks on unfocus or unlock request.
            let browser_locked = self.pointer_lock_active.get();
            if browser_locked
                && (!self.window_focused
                    || st.free_orbit_camera
                    || !st.host.input.cursor_lock_requested)
            {
                if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
                    doc.exit_pointer_lock();
                }
                self.pointer_lock_active.set(false);
                st.host.input.cursor_locked = false;
                self.needs_silent_cursor_resync = true;
            } else {
                if !browser_locked && st.host.input.cursor_locked {
                    self.needs_silent_cursor_resync = true;
                }
                st.host.input.cursor_locked = browser_locked;
                if browser_locked {
                    st.host.input.set_mouse_pos_silent(
                        st.surface_config.width as f32 * 0.5,
                        st.surface_config.height as f32 * 0.5,
                    );
                }
            }

            let _ = st.host.tick_frame(
                &st.gpu.device,
                &st.gpu.queue,
                dt,
                st.surface_config.width,
                st.surface_config.height,
            );

            let frame = match st.surface.get_current_texture() {
                Ok(f) => f,
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    st.surface.configure(&st.gpu.device, &st.surface_config);
                    return;
                }
                Err(wgpu::SurfaceError::Timeout) => return,
                Err(e) => {
                    report_web_error(&format!("WebGPU Surface error: {e}"));
                    return;
                }
            };
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = st
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("splax_web_frame_encoder"),
                });
            st.host
                .encode_render_to_view(&st.gpu.device, &st.gpu.queue, &mut encoder, &view);
            st.gpu.queue.submit(Some(encoder.finish()));
            frame.present();
            self.rendered_frames = self.rendered_frames.saturating_add(1);
            if self.rendered_frames <= 3 || self.rendered_frames % 15 == 0 {
                self.publish_telemetry();
            }
        }
    }

    impl ApplicationHandler<WebEvent> for WebPlayerApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.window.is_some() {
                return;
            }
            let Some(web_win) = web_sys::window() else {
                report_web_error("Missing browser window");
                return;
            };
            let Some(doc) = web_win.document() else {
                report_web_error("Missing browser document");
                return;
            };
            let Some(canvas) = doc
                .get_element_by_id(&self.canvas_id)
                .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            else {
                report_web_error(&format!("Canvas '#{}' not found in DOM", self.canvas_id));
                return;
            };

            let dpr = web_win.device_pixel_ratio().clamp(1.0, 2.0);
            let rect = canvas.get_bounding_client_rect();
            let init_w = ((rect.width().max(320.0)) * dpr).round() as u32;
            let init_h = ((rect.height().max(200.0)) * dpr).round() as u32;
            canvas.set_width(init_w);
            canvas.set_height(init_h);

            let attrs = Window::default_attributes()
                .with_title("SplaX WebGPU Player")
                .with_inner_size(PhysicalSize::new(init_w, init_h))
                .with_canvas(Some(canvas));
            let window = match event_loop.create_window(attrs) {
                Ok(w) => Arc::new(w),
                Err(e) => {
                    report_web_error(&format!("winit create_window failed: {e}"));
                    return;
                }
            };
            self.window = Some(window.clone());

            let pak_bytes = self.pak_bytes.take().unwrap_or_default();
            let boot = self.boot.clone();
            let proxy = self.proxy.clone();
            let scale_factor = dpr as f32;

            wasm_bindgen_futures::spawn_local(async move {
                let storage: Arc<dyn UserStorage> = Arc::new(BrowserUserStorage::new("web_game"));
                let project = match ProjectContext::from_pak_bytes(pak_bytes, storage) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = proxy.send_event(WebEvent::InitFailed(format!(
                            "Failed to open game.splaxpak: {e}"
                        )));
                        return;
                    }
                };
                let (gpu, surface, surface_config) =
                    match GpuContext::new_windowed_async(window.clone(), init_w, init_h).await {
                        Ok(tuple) => tuple,
                        Err(e) => {
                            let _ = proxy.send_event(WebEvent::InitFailed(format!(
                                "WebGPU initialization failed: {e}"
                            )));
                            return;
                        }
                    };

                let free_orbit_camera =
                    boot.free_orbit_camera || project.manifest.shipping.free_orbit_camera;
                let mut host = EngineHost::new_with_project(
                    &gpu.device,
                    &gpu.queue,
                    surface_config.format,
                    surface_config.width,
                    surface_config.height,
                    project,
                    None,
                );
                let tier = match boot.quality_tier.as_deref() {
                    Some("high") => RenderQualityTier::High,
                    Some("mobile") => RenderQualityTier::Mobile,
                    _ => RenderQualityTier::Medium,
                };
                host.set_platform_metrics(PlatformMetrics {
                    platform: PlatformKind::Web,
                    quality_tier: tier,
                    scale_factor,
                    ..PlatformMetrics::default()
                });
                host.preview_game_camera = !free_orbit_camera;
                host.adopt_primary_camera();
                host.enter_play();

                let _ = proxy.send_event(WebEvent::GpuReady(Box::new(ReadyPayload {
                    gpu,
                    surface,
                    surface_config,
                    host,
                    free_orbit_camera,
                })));
            });
        }

        fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: WebEvent) {
            match event {
                WebEvent::GpuReady(payload) => {
                    log::info!(
                        "SplaX WebGPU ready: {:?} ({}x{}, {} splats)",
                        payload.gpu.adapter.get_info().backend,
                        payload.surface_config.width,
                        payload.surface_config.height,
                        payload.host.pool.splat_count
                    );
                    self.ready = Some(*payload);
                    self.last_frame = Instant::now();
                    self.publish_telemetry();
                    if let Some(cb) = js_sys::Reflect::get(
                        &js_sys::global(),
                        &JsValue::from_str("__splaxOnReady"),
                    )
                    .ok()
                    .and_then(|v| v.dyn_into::<js_sys::Function>().ok())
                    {
                        let _ = cb.call0(&JsValue::NULL);
                    }
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                WebEvent::InitFailed(msg) => {
                    report_web_error(&msg);
                }
            }
        }

        fn window_event(
            &mut self,
            _event_loop: &ActiveEventLoop,
            _window_id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::Resized(size) => {
                    if size.width > 0 && size.height > 0 {
                        if let Some(ref mut st) = self.ready {
                            st.surface_config.width = size.width;
                            st.surface_config.height = size.height;
                            st.surface.configure(&st.gpu.device, &st.surface_config);
                        }
                    }
                }
                WindowEvent::RedrawRequested => {
                    self.render_frame();
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    self.unlock_audio_if_needed();
                    let pressed = state == ElementState::Pressed;
                    if !pressed && self.swallow_capture_release == Some(button) {
                        self.swallow_capture_release = None;
                        return;
                    }
                    if let Some(ref mut st) = self.ready {
                        let currently_locked = self.pointer_lock_active.get();
                        if pressed
                            && self.window_focused
                            && !st.free_orbit_camera
                            && !currently_locked
                            && (st.host.input.cursor_lock_requested
                                || st.host.input.cursor_relock_on_next_click)
                        {
                            st.host.input.cursor_relock_on_next_click = false;
                            st.host.input.cursor_lock_requested = true;
                            self.swallow_capture_release = Some(button);
                            st.host.input.record_cursor_capture_click();
                            if let Some(canvas) = web_sys::window()
                                .and_then(|w| w.document())
                                .and_then(|d| d.get_element_by_id(&self.canvas_id))
                            {
                                canvas.request_pointer_lock();
                            }
                            return;
                        }
                        match button {
                            MouseButton::Left => {
                                self.lmb = pressed;
                                if pressed {
                                    st.host.input.press_key("mouse_left");
                                } else {
                                    st.host.input.release_key("mouse_left");
                                }
                            }
                            MouseButton::Right => {
                                self.rmb = pressed;
                                if pressed {
                                    st.host.input.press_key("mouse_right");
                                } else {
                                    st.host.input.release_key("mouse_right");
                                }
                            }
                            MouseButton::Middle => {
                                if pressed {
                                    st.host.input.press_key("mouse_middle");
                                } else {
                                    st.host.input.release_key("mouse_middle");
                                }
                            }
                            _ => {}
                        }
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let prev = self.last_cursor.replace((position.x, position.y));
                    if let Some(ref mut st) = self.ready {
                        if !self.pointer_lock_active.get() {
                            if self.needs_silent_cursor_resync {
                                self.needs_silent_cursor_resync = false;
                                st.host
                                    .input
                                    .set_mouse_pos_silent(position.x as f32, position.y as f32);
                            } else {
                                st.host
                                    .input
                                    .set_mouse_pos(position.x as f32, position.y as f32);
                            }
                        }
                        let (dx, dy) = prev
                            .map(|(px, py)| ((position.x - px) as f32, (position.y - py) as f32))
                            .unwrap_or((0.0, 0.0));
                        if st.free_orbit_camera {
                            if self.lmb {
                                st.host.state.camera.orbit(dx, dy);
                            } else if self.rmb {
                                st.host.state.camera.pan(
                                    dx,
                                    dy,
                                    st.surface_config.height.max(1) as f32,
                                );
                            }
                        }
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let y = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.05,
                    };
                    if let Some(ref mut st) = self.ready {
                        st.host.input.add_mouse_wheel(y);
                        if st.free_orbit_camera {
                            st.host.state.camera.zoom(y);
                        }
                    }
                }
                WindowEvent::Touch(touch) => {
                    self.unlock_audio_if_needed();
                    if let Some(ref mut st) = self.ready {
                        let w = st.surface_config.width.max(1) as f32;
                        let h = st.surface_config.height.max(1) as f32;
                        let phase = match touch.phase {
                            winit::event::TouchPhase::Started => TouchPhase::Started,
                            winit::event::TouchPhase::Moved => TouchPhase::Moved,
                            winit::event::TouchPhase::Ended => TouchPhase::Ended,
                            winit::event::TouchPhase::Cancelled => TouchPhase::Cancelled,
                        };
                        st.host.on_touch(
                            touch.id,
                            phase,
                            (touch.location.x as f32) / w,
                            (touch.location.y as f32) / h,
                        );
                    }
                }
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(code),
                            state,
                            repeat,
                            ..
                        },
                    ..
                } => {
                    self.unlock_audio_if_needed();
                    if !repeat {
                        if let Some(name) = keycode_to_name(code) {
                            if let Some(ref mut st) = self.ready {
                                if state == ElementState::Pressed {
                                    st.host.input.press_key(name);
                                } else {
                                    st.host.input.release_key(name);
                                }
                            }
                        }
                    }
                }
                WindowEvent::Focused(focused) => {
                    self.window_focused = focused;
                    if !focused {
                        self.lmb = false;
                        self.rmb = false;
                        self.swallow_capture_release = None;
                        if self.pointer_lock_active.get() {
                            if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
                                doc.exit_pointer_lock();
                            }
                            self.pointer_lock_active.set(false);
                        }
                        if let Some(ref mut st) = self.ready {
                            st.host.input.clear_transient_input();
                            st.host.input.cursor_lock_requested = false;
                            st.host.input.cursor_relock_on_next_click = false;
                        }
                    }
                }
                _ => {}
            }
        }

        fn device_event(
            &mut self,
            _event_loop: &ActiveEventLoop,
            _device_id: DeviceId,
            event: DeviceEvent,
        ) {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                if self.pointer_lock_active.get() {
                    if let Some(ref mut st) = self.ready {
                        st.host.input.add_mouse_delta(dx as f32, dy as f32);
                    }
                }
            }
        }

        fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }

    fn keycode_to_name(code: KeyCode) -> Option<&'static str> {
        Some(match code {
            KeyCode::KeyA => "a",
            KeyCode::KeyB => "b",
            KeyCode::KeyC => "c",
            KeyCode::KeyD => "d",
            KeyCode::KeyE => "e",
            KeyCode::KeyF => "f",
            KeyCode::KeyG => "g",
            KeyCode::KeyH => "h",
            KeyCode::KeyI => "i",
            KeyCode::KeyJ => "j",
            KeyCode::KeyK => "k",
            KeyCode::KeyL => "l",
            KeyCode::KeyM => "m",
            KeyCode::KeyN => "n",
            KeyCode::KeyO => "o",
            KeyCode::KeyP => "p",
            KeyCode::KeyQ => "q",
            KeyCode::KeyR => "r",
            KeyCode::KeyS => "s",
            KeyCode::KeyT => "t",
            KeyCode::KeyU => "u",
            KeyCode::KeyV => "v",
            KeyCode::KeyW => "w",
            KeyCode::KeyX => "x",
            KeyCode::KeyY => "y",
            KeyCode::KeyZ => "z",
            KeyCode::Digit0 => "0",
            KeyCode::Digit1 => "1",
            KeyCode::Digit2 => "2",
            KeyCode::Digit3 => "3",
            KeyCode::Digit4 => "4",
            KeyCode::Digit5 => "5",
            KeyCode::Digit6 => "6",
            KeyCode::Digit7 => "7",
            KeyCode::Digit8 => "8",
            KeyCode::Digit9 => "9",
            KeyCode::Space => "space",
            KeyCode::Enter => "enter",
            KeyCode::Escape => "escape",
            KeyCode::Tab => "tab",
            KeyCode::ShiftLeft | KeyCode::ShiftRight => "shift",
            KeyCode::ControlLeft | KeyCode::ControlRight => "ctrl",
            KeyCode::AltLeft | KeyCode::AltRight => "alt",
            KeyCode::ArrowUp => "up",
            KeyCode::ArrowDown => "down",
            KeyCode::ArrowLeft => "left",
            KeyCode::ArrowRight => "right",
            _ => return None,
        })
    }

    thread_local! {
        static STARTED: RefCell<bool> = const { RefCell::new(false) };
    }

    /// Primary browser entry point invoked by `boot.js` after streaming `game.splaxpak`.
    #[wasm_bindgen]
    pub fn start_web_player(
        canvas_id: String,
        pak_bytes: Vec<u8>,
        boot_json: String,
    ) -> Result<(), JsValue> {
        let already = STARTED.with(|s| {
            let mut b = s.borrow_mut();
            let prev = *b;
            *b = true;
            prev
        });
        if already {
            return Err(JsValue::from_str("SplaX WebGPU player is already running"));
        }

        std::panic::set_hook(Box::new(|info| {
            report_web_error(&format!("SplaX WASM panic: {info}"));
        }));

        init_global_logger(LogLevel::Info, false, LogLevel::Warn);
        global_log_hub().set_console_sink(Some(web_console_sink));

        let boot: WebBootConfig = serde_json::from_str(&boot_json).unwrap_or_default();
        let event_loop = EventLoop::<WebEvent>::with_user_event()
            .build()
            .map_err(|e| JsValue::from_str(&format!("EventLoop::build failed: {e}")))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let proxy = event_loop.create_proxy();

        let pointer_lock_active = Rc::new(Cell::new(false));
        let mut pointer_lock_closures: Vec<Closure<dyn FnMut()>> = Vec::new();
        if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
            let cid = canvas_id.clone();
            let flag = pointer_lock_active.clone();
            let on_change = Closure::<dyn FnMut()>::new(move || {
                let locked = web_sys::window()
                    .and_then(|w| w.document())
                    .and_then(|d| d.pointer_lock_element())
                    .map(|el| el.id() == cid)
                    .unwrap_or(false);
                flag.set(locked);
            });
            let _ = doc.add_event_listener_with_callback(
                "pointerlockchange",
                on_change.as_ref().unchecked_ref(),
            );
            pointer_lock_closures.push(on_change);

            let flag_err = pointer_lock_active.clone();
            let on_err = Closure::<dyn FnMut()>::new(move || {
                flag_err.set(false);
            });
            let _ = doc.add_event_listener_with_callback(
                "pointerlockerror",
                on_err.as_ref().unchecked_ref(),
            );
            pointer_lock_closures.push(on_err);
        }

        // Register synchronous read-only SpringArm probe bridge on `globalThis.__splaxProbeSpringArm`
        // accepting a single 10-element JS Array `[ox, oy, oz, dx, dy, dz, max_dist, radius, mask, ignore_json]`
        // (within wasm-bindgen WasmClosure arity limits and 100% CSP-safe without `new Function`).
        let probe_cb = Closure::<dyn Fn(js_sys::Array) -> JsValue>::new(|args: js_sys::Array| {
            let f = |i: u32| args.get(i).as_f64().unwrap_or(0.0) as f32;
            let mask = args.get(8).as_f64().map(|v| v as u32).unwrap_or(u32::MAX);
            let ignore_json = args.get(9).as_string().unwrap_or_default();
            splax_probe_spring_arm_wasm(
                f(0),
                f(1),
                f(2),
                f(3),
                f(4),
                f(5),
                f(6),
                f(7),
                mask,
                &ignore_json,
            )
        });
        set_global_js_prop("__splaxProbeSpringArm", probe_cb.into_js_value());

        let cast_cb = Closure::<dyn Fn(js_sys::Array) -> JsValue>::new(|args: js_sys::Array| {
            let f = |i: u32| args.get(i).as_f64().unwrap_or(0.0) as f32;
            let filter_json = args.get(8).as_string().unwrap_or_default();
            splax_spatial_cast_wasm(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), &filter_json)
        });
        set_global_js_prop("__splaxSpatialCast", cast_cb.into_js_value());

        let surface_cb =
            Closure::<dyn Fn(js_sys::Array) -> JsValue>::new(|args: js_sys::Array| {
                let f = |i: u32| args.get(i).as_f64().unwrap_or(0.0) as f32;
                splax_resolve_surface_wasm(f(0), f(1), f(2), args.get(3))
            });
        set_global_js_prop("__splaxResolveSurface", surface_cb.into_js_value());

        let preview_cb =
            Closure::<dyn Fn(JsValue) -> JsValue>::new(|arg: JsValue| {
                let ev_json = arg.as_string().unwrap_or_default();
                splax_preview_contact_wasm(&ev_json)
            });
        set_global_js_prop("__splaxPreviewContact", preview_cb.into_js_value());

        let app = WebPlayerApp {
            canvas_id,
            pak_bytes: Some(pak_bytes),
            boot,
            proxy,
            window: None,
            ready: None,
            audio_unlocked: false,
            pointer_lock_active,
            window_focused: true,
            swallow_capture_release: None,
            needs_silent_cursor_resync: false,
            _pointer_lock_closures: pointer_lock_closures,
            lmb: false,
            rmb: false,
            last_cursor: None,
            last_frame: Instant::now(),
            rendered_frames: 0,
        };
        event_loop.spawn_app(app);
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
pub use web_app::{
    splax_preview_contact_wasm, splax_probe_spring_arm_wasm, splax_resolve_surface_wasm,
    splax_spatial_cast_wasm, start_web_player,
};
