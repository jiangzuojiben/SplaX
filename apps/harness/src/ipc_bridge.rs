//! Non-blocking IPC Bridge ("Unreal Connect" paradigm) for standalone `splax-harness`.
//!
//! Discovers live `splax-studio` / `splax-player` instances from the standard SplaX
//! instance descriptor directory, marshals HTTP JSON-RPC 2.0 requests on a dedicated
//! background thread so the 2D Canvas UI stays silky 60fps, and executes optional
//! local Reference-Image generation providers (`LocalCommand` / `LocalHttpJson`) cleanly.

use base64::Engine;
use crossbeam_channel::{Receiver, Sender, unbounded};
use engine_core::i18n::{t, tf};
use engine_pipeline::{ImageGenProvider, ImageGenProviderKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceDescriptor {
    pub pid: u32,
    pub app_kind: String,
    pub started_at_unix: u64,
    pub workspace: String,
    #[serde(default)]
    pub project_root: Option<String>,
    pub scene: String,
    pub endpoint: String,
    pub token: String,
    pub protocol_version: u32,
}

pub fn instances_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("splax").join("instances")
    } else if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        PathBuf::from(xdg).join("splax").join("instances")
    } else {
        std::env::temp_dir().join("splax-instances")
    }
}

fn probe_instance_alive(rpc_endpoint: &str) -> bool {
    let Some(rest) = rpc_endpoint.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let Ok(addr) = host_port.parse::<SocketAddr>() else {
        return false;
    };
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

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
        }
    }
    alive.sort_by_key(|d| std::cmp::Reverse(d.started_at_unix));
    alive
}

#[derive(Clone, Debug)]
pub struct ConnectionTarget {
    pub endpoint: String,
    pub token: String,
    pub pid: Option<u32>,
    pub app_kind: String,
    pub scene: String,
    #[allow(dead_code)]
    pub project_root: Option<String>,
}

impl From<InstanceDescriptor> for ConnectionTarget {
    fn from(d: InstanceDescriptor) -> Self {
        Self {
            endpoint: d.endpoint,
            token: d.token,
            pid: Some(d.pid),
            app_kind: d.app_kind,
            scene: d.scene,
            project_root: d.project_root,
        }
    }
}

#[derive(Debug)]
pub enum BridgeRequest {
    Rpc {
        tag: String,
        target: ConnectionTarget,
        method: String,
        params: Value,
    },
    GenerateReferenceImage {
        provider: ImageGenProvider,
        prompt: String,
        out_path: PathBuf,
        ref_path: Option<PathBuf>,
        node_id: String,
        title: String,
    },
}

#[derive(Debug)]
pub enum BridgeReply {
    Rpc {
        tag: String,
        method: String,
        result: Result<Value, String>,
    },
    ReferenceImageGenerated {
        node_id: String,
        title: String,
        result: Result<PathBuf, String>,
    },
}

pub struct AsyncIpcBridge {
    tx: Sender<BridgeRequest>,
    rx: Receiver<BridgeReply>,
}

impl AsyncIpcBridge {
    pub fn spawn() -> Self {
        let (req_tx, req_rx) = unbounded::<BridgeRequest>();
        let (rep_tx, rep_rx) = unbounded::<BridgeReply>();

        let _ = std::thread::Builder::new()
            .name("splax-harness-ipc".to_string())
            .spawn(move || {
                let agent = ureq::AgentBuilder::new()
                    .timeout(Duration::from_secs(30))
                    .build();
                while let Ok(req) = req_rx.recv() {
                    match req {
                        BridgeRequest::Rpc {
                            tag,
                            target,
                            method,
                            params,
                        } => {
                            let res = send_rpc(&agent, &target, &method, params);
                            let _ = rep_tx.send(BridgeReply::Rpc {
                                tag,
                                method,
                                result: res,
                            });
                        }
                        BridgeRequest::GenerateReferenceImage {
                            provider,
                            prompt,
                            out_path,
                            ref_path,
                            node_id,
                            title,
                        } => {
                            let res = run_image_provider(
                                &agent,
                                &provider,
                                &prompt,
                                &out_path,
                                ref_path.as_deref(),
                            );
                            let _ = rep_tx.send(BridgeReply::ReferenceImageGenerated {
                                node_id,
                                title,
                                result: res,
                            });
                        }
                    }
                }
            });

        Self {
            tx: req_tx,
            rx: rep_rx,
        }
    }

    pub fn call_rpc(
        &self,
        tag: impl Into<String>,
        target: ConnectionTarget,
        method: impl Into<String>,
        params: Value,
    ) {
        let _ = self.tx.send(BridgeRequest::Rpc {
            tag: tag.into(),
            target,
            method: method.into(),
            params,
        });
    }

    pub fn generate_reference(
        &self,
        provider: ImageGenProvider,
        prompt: String,
        out_path: PathBuf,
        ref_path: Option<PathBuf>,
        node_id: String,
        title: String,
    ) {
        let _ = self.tx.send(BridgeRequest::GenerateReferenceImage {
            provider,
            prompt,
            out_path,
            ref_path,
            node_id,
            title,
        });
    }

    pub fn poll_replies(&self) -> Vec<BridgeReply> {
        let mut out = Vec::new();
        while let Ok(r) = self.rx.try_recv() {
            out.push(r);
        }
        out
    }
}

fn send_rpc(
    agent: &ureq::Agent,
    target: &ConnectionTarget,
    method: &str,
    params: Value,
) -> Result<Value, String> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    });
    let mut req = agent.post(&target.endpoint);
    if !target.token.is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", target.token));
    }
    let resp = req.send_json(body).map_err(|e| {
        let ep = &target.endpoint;
        tf("harness.ipc.ipc_connection_ep_failed_e", &[("ep", &ep), ("e", &e)]) /* IPC connection to {ep} failed: {e} */
    })?;
    let json_val: Value = resp.into_json().map_err(|e| {
        tf("harness.ipc.invalid_json_rpc_response_e", &[("e", &e)]) /* Invalid JSON-RPC response: {e} */
    })?;
    if let Some(err) = json_val.get("error") {
        let msg = err
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| t("harness.ipc.unknown_rpc_error") /* Unknown RPC error */);
        return Err(msg.to_string());
    }
    Ok(json_val.get("result").cloned().unwrap_or(Value::Null))
}

fn run_image_provider(
    agent: &ureq::Agent,
    provider: &ImageGenProvider,
    prompt: &str,
    out_path: &Path,
    ref_path: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            let p = parent.display();
            tf("harness.ipc.failed_creating_artifact_dir_p", &[("p", &p), ("e", &e)]) /* Failed creating artifact dir '{p}': {e} */
        })?;
    }
    let out_str = out_path.display().to_string();
    let ref_str = ref_path
        .map(|p| p.display().to_string())
        .unwrap_or_default();

    match &provider.kind {
        ImageGenProviderKind::LocalCommand { program, args } => {
            let expanded: Vec<String> = args
                .iter()
                .map(|a| {
                    a.replace("{prompt}", prompt)
                        .replace("{out}", &out_str)
                        .replace("{ref}", &ref_str)
                })
                .collect();
            let output = std::process::Command::new(program)
                .args(&expanded)
                .output()
                .map_err(|e| {
                    tf("harness.ipc.failed_running_provider_command_program", &[("program", &program), ("e", &e)]) /* Failed running provider command '{program}': {e} */
                })?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let status = output.status;
                let pid = &provider.id;
                let err_trim = stderr.trim();
                return Err(tf("harness.ipc.provider_pid_exited_status_err", &[("pid", &pid), ("status", &status), ("err_trim", &err_trim)]) /* Provider '{pid}' exited with {status}: {err_trim} */);
            }
            if !out_path.exists() {
                let pid = &provider.id;
                let out_disp = out_path.display();
                return Err(tf("harness.ipc.provider_pid_succeeded_but_did", &[("pid", &pid), ("out_disp", &out_disp)]) /* Provider '{pid}' succeeded but did not write expected output '{out_disp}' */);
            }
            Ok(out_path.to_path_buf())
        }
        ImageGenProviderKind::LocalHttpJson { url, extra_fields } => {
            let mut payload = match extra_fields {
                Value::Object(map) => Value::Object(map.clone()),
                _ => json!({}),
            };
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("prompt".into(), json!(prompt));
                obj.insert("out_path".into(), json!(out_str));
                if !ref_str.is_empty() {
                    obj.insert("reference_path".into(), json!(ref_str));
                }
            }
            let pid = &provider.id;
            let resp = agent.post(url).send_json(payload).map_err(|e| {
                tf("harness.ipc.http_provider_pid_post_url", &[("pid", &pid), ("url", &url), ("e", &e)]) /* HTTP provider '{pid}' POST {url} failed: {e} */
            })?;
            let val: Value = resp.into_json().map_err(|e| {
                tf("harness.ipc.http_provider_pid_returned_non", &[("pid", &pid), ("e", &e)]) /* HTTP provider '{pid}' returned non-JSON: {e} */
            })?;
            if let Some(b64) = val.get("image_base64").and_then(|v| v.as_str()) {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| {
                        tf("harness.ipc.invalid_image_base64_from_provider", &[("e", &e)]) /* Invalid image_base64 from provider: {e} */
                    })?;
                std::fs::write(out_path, bytes).map_err(|e| {
                    tf("harness.ipc.failed_writing_decoded_image_e", &[("e", &e)]) /* Failed writing decoded image: {e} */
                })?;
                return Ok(out_path.to_path_buf());
            }
            if let Some(p) = val.get("image_path").and_then(|v| v.as_str()) {
                let src = PathBuf::from(p);
                if src.exists() {
                    if src != out_path {
                        let _ = std::fs::copy(&src, out_path);
                    }
                    return Ok(if out_path.exists() {
                        out_path.to_path_buf()
                    } else {
                        src
                    });
                }
            }
            if out_path.exists() {
                Ok(out_path.to_path_buf())
            } else {
                Err(tf("harness.ipc.http_provider_pid_response_missing", &[("pid", &pid)]) /* HTTP provider '{pid}' response missing 'image_base64' or existing 'image_path' */)
            }
        }
    }
}
