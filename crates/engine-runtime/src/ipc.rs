#[cfg(feature = "native-ipc")]
use crossbeam_channel::bounded;
use crossbeam_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
#[cfg(feature = "native-ipc")]
use std::path::PathBuf;
#[cfg(feature = "native-ipc")]
use std::sync::Arc;
#[cfg(feature = "native-ipc")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "native-ipc")]
use std::thread::JoinHandle;
#[cfg(feature = "native-ipc")]
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// On-disk discovery descriptor written by every running Studio or Player instance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceDescriptor {
    pub pid: u32,
    pub app_kind: String,
    pub started_at_unix: u64,
    pub workspace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_root: Option<String>,
    pub scene: String,
    pub endpoint: String,
    pub token: String,
    pub protocol_version: u32,
}

#[derive(Debug)]
pub struct PendingRpc {
    pub method: String,
    pub params: serde_json::Value,
    pub reply: Sender<Result<serde_json::Value, (i32, String)>>,
}

/// Embedded localhost HTTP JSON-RPC 2.0 server (`127.0.0.1:0` + Bearer token).
/// Marshals all incoming Agent/CLI requests onto the main engine thread via `crossbeam_channel`
/// so ECS, `CommandBus`, and `wgpu` stay strictly single-writer and lock-free.
#[cfg(feature = "native-ipc")]
pub struct IpcServer {
    pub descriptor: InstanceDescriptor,
    pub rx: Receiver<PendingRpc>,
    descriptor_path: PathBuf,
    stop_flag: Arc<AtomicBool>,
    server: Arc<tiny_http::Server>,
    thread: Option<JoinHandle<()>>,
}

#[cfg(not(feature = "native-ipc"))]
pub struct IpcServer {
    pub descriptor: InstanceDescriptor,
    pub rx: Receiver<PendingRpc>,
}

#[cfg(not(feature = "native-ipc"))]
impl IpcServer {
    pub fn start(
        _app_kind: impl Into<String>,
        _scene_name: impl Into<String>,
        _wake_fn: std::sync::Arc<dyn Fn() + Send + Sync>,
        _write_discovery_file: bool,
    ) -> Result<Self, String> {
        Err("Localhost IPC server is disabled in this target build".to_string())
    }

    pub fn update_scene_name(&mut self, scene_name: impl Into<String>) {
        self.descriptor.scene = scene_name.into();
    }

    pub fn set_project_root(&mut self, root: Option<String>) {
        self.descriptor.project_root = root;
    }
}

#[cfg(feature = "native-ipc")]
impl IpcServer {
    pub fn start(
        app_kind: impl Into<String>,
        scene_name: impl Into<String>,
        wake_fn: Arc<dyn Fn() + Send + Sync>,
        write_discovery_file: bool,
    ) -> Result<Self, String> {
        let server = Arc::new(
            tiny_http::Server::http("127.0.0.1:0")
                .map_err(|e| format!("Failed to bind IPC HTTP server: {e}"))?,
        );
        let addr = server
            .server_addr()
            .to_ip()
            .ok_or_else(|| "IPC server has no IP address".to_string())?;
        let endpoint = format!("http://{addr}/rpc");
        let pid = std::process::id();
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let token = generate_bearer_token(pid, now_unix, addr.port());
        let workspace = std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default();

        let descriptor = InstanceDescriptor {
            pid,
            app_kind: app_kind.into(),
            started_at_unix: now_unix,
            workspace,
            project_root: None,
            scene: scene_name.into(),
            endpoint,
            token: token.clone(),
            protocol_version: 1,
        };

        let descriptor_path = instances_dir().join(format!("instance-{pid}-{}.json", addr.port()));
        if write_discovery_file {
            let _ = std::fs::create_dir_all(instances_dir());
            if let Ok(json) = serde_json::to_string_pretty(&descriptor) {
                let tmp = descriptor_path.with_extension("json.tmp");
                if std::fs::write(&tmp, &json).is_ok() {
                    let _ = std::fs::rename(&tmp, &descriptor_path);
                }
            }
        }

        let (tx, rx) = crossbeam_channel::unbounded::<PendingRpc>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = stop_flag.clone();
        let expected_auth = format!("Bearer {token}");

        let server_bg = server.clone();
        let thread = std::thread::Builder::new()
            .name("splax-ipc".to_string())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let req = match server_bg.recv_timeout(Duration::from_millis(80)) {
                        Ok(Some(r)) => r,
                        Ok(None) => continue,
                        Err(_) => break,
                    };
                    handle_http_request(req, &expected_auth, &tx, &wake_fn);
                }
            })
            .map_err(|e| format!("Failed to spawn IPC thread: {e}"))?;

        log::info!(
            "SplaX IPC listening on {} (pid={})",
            descriptor.endpoint,
            pid
        );

        Ok(Self {
            descriptor,
            rx,
            descriptor_path,
            stop_flag,
            server,
            thread: Some(thread),
        })
    }

    pub fn update_scene_name(&mut self, scene_name: impl Into<String>) {
        self.descriptor.scene = scene_name.into();
        self.flush_descriptor();
    }

    pub fn set_project_root(&mut self, root: Option<String>) {
        self.descriptor.project_root = root;
        self.flush_descriptor();
    }

    fn flush_descriptor(&self) {
        if self.descriptor_path.exists() {
            if let Ok(json) = serde_json::to_string_pretty(&self.descriptor) {
                let tmp = self.descriptor_path.with_extension("json.tmp");
                if std::fs::write(&tmp, &json).is_ok() {
                    let _ = std::fs::rename(&tmp, &self.descriptor_path);
                }
            }
        }
    }
}

#[cfg(feature = "native-ipc")]
impl Drop for IpcServer {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.server.unblock();
        while let Ok(req) = self.rx.try_recv() {
            let _ = req
                .reply
                .send(Err((-32000, "Engine shutting down".to_string())));
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        let _ = std::fs::remove_file(&self.descriptor_path);
    }
}

#[cfg(feature = "native-ipc")]
fn handle_http_request(
    mut req: tiny_http::Request,
    expected_auth: &str,
    tx: &Sender<PendingRpc>,
    wake_fn: &Arc<dyn Fn() + Send + Sync>,
) {
    let url = req.url().to_string();
    if req.method() == &tiny_http::Method::Get && url == "/health" {
        let resp = tiny_http::Response::from_string(r#"{"ok":true}"#).with_header(json_header());
        let _ = req.respond(resp);
        return;
    }

    if req.method() != &tiny_http::Method::Post || url != "/rpc" {
        let resp = tiny_http::Response::from_string(r#"{"error":"not_found"}"#)
            .with_status_code(404)
            .with_header(json_header());
        let _ = req.respond(resp);
        return;
    }

    // Constant-length Bearer token verification
    let auth_ok = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Authorization"))
        .map(|h| h.value.as_str() == expected_auth)
        .unwrap_or(false);
    if !auth_ok {
        let resp = tiny_http::Response::from_string(r#"{"error":"unauthorized"}"#)
            .with_status_code(401)
            .with_header(json_header());
        let _ = req.respond(resp);
        return;
    }

    let mut body = String::new();
    if req.as_reader().read_to_string(&mut body).is_err() {
        let resp = tiny_http::Response::from_string(r#"{"error":"bad_body"}"#)
            .with_status_code(400)
            .with_header(json_header());
        let _ = req.respond(resp);
        return;
    }

    let parsed: serde_json::Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            let err_json = serde_json::json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            });
            let _ = req.respond(
                tiny_http::Response::from_string(err_json.to_string()).with_header(json_header()),
            );
            return;
        }
    };

    let id = parsed.get("id").cloned().unwrap_or(serde_json::Value::Null);
    let Some(method) = parsed.get("method").and_then(|m| m.as_str()).map(|s| s.to_string()) else {
        let err_json = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32600, "message": "Missing method" }
        });
        let _ = req.respond(
            tiny_http::Response::from_string(err_json.to_string()).with_header(json_header()),
        );
        return;
    };
    let params = parsed
        .get("params")
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    let (reply_tx, reply_rx) = bounded(1);
    if tx
        .send(PendingRpc {
            method,
            params,
            reply: reply_tx,
        })
        .is_err()
    {
        let err_json = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32000, "message": "Engine shutting down" }
        });
        let _ = req.respond(
            tiny_http::Response::from_string(err_json.to_string()).with_header(json_header()),
        );
        return;
    }

    wake_fn();

    let resp_json = match reply_rx.recv_timeout(Duration::from_secs(60)) {
        Ok(Ok(result)) => serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        }),
        Ok(Err((code, message))) => serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message },
        }),
        Err(_) => serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32001, "message": "Engine main-loop RPC timeout" },
        }),
    };

    let _ = req.respond(
        tiny_http::Response::from_string(resp_json.to_string()).with_header(json_header()),
    );
}

#[cfg(feature = "native-ipc")]
fn json_header() -> tiny_http::Header {
    tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap()
}

#[cfg(feature = "native-ipc")]
pub fn instances_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("splax").join("instances")
    } else if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        PathBuf::from(xdg).join("splax").join("instances")
    } else {
        std::env::temp_dir().join("splax-instances")
    }
}

/// Discover live running SplaX Studio/Player instances, automatically pruning stale descriptors.
#[cfg(not(feature = "native-ipc"))]
pub fn discover_instances() -> Vec<InstanceDescriptor> {
    Vec::new()
}

/// Discover live running SplaX Studio/Player instances, automatically pruning stale descriptors.
#[cfg(feature = "native-ipc")]
pub fn discover_instances() -> Vec<InstanceDescriptor> {
    let dir = instances_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut alive = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(desc) = serde_json::from_str::<InstanceDescriptor>(&text) else {
            continue;
        };
        if probe_instance_alive(&desc.endpoint) {
            alive.push(desc);
        } else {
            let _ = std::fs::remove_file(&path);
        }
    }
    alive.sort_by_key(|d| std::cmp::Reverse(d.started_at_unix));
    alive
}

#[cfg(feature = "native-ipc")]
fn probe_instance_alive(rpc_endpoint: &str) -> bool {
    // Fast TCP connect check against 127.0.0.1:port (<2ms)
    let Some(rest) = rpc_endpoint.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let Ok(addr) = host_port.parse::<std::net::SocketAddr>() else {
        return false;
    };
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

#[cfg(feature = "native-ipc")]
fn generate_bearer_token(pid: u32, secs: u64, port: u16) -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    // Gather OS-seeded SipHash entropy + high-res clock + stack/heap addresses -> SHA-256 256-bit Bearer token
    let mut seed_bytes = Vec::with_capacity(96);
    seed_bytes.extend_from_slice(&pid.to_le_bytes());
    seed_bytes.extend_from_slice(&secs.to_le_bytes());
    seed_bytes.extend_from_slice(&port.to_le_bytes());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    seed_bytes.extend_from_slice(&nanos.to_le_bytes());
    for i in 0u64..4 {
        let rs = RandomState::new();
        let mut h = rs.build_hasher();
        h.write_u64(i ^ (&seed_bytes as *const Vec<u8> as u64));
        seed_bytes.extend_from_slice(&h.finish().to_le_bytes());
    }
    engine_vfs::sha256_hex(&seed_bytes)
}
