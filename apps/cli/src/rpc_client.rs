use engine_runtime::ipc::{InstanceDescriptor, discover_instances};
use serde_json::Value;
use std::path::Path;
use std::time::Duration;

pub struct RpcClient {
    pub endpoint: String,
    pub token: String,
    pub pid: Option<u32>,
    pub timeout_ms: u64,
}

impl RpcClient {
    /// Resolve `--attach <auto|pid|http://...>` into a connected JSON-RPC 2.0 client.
    pub fn resolve(
        target: &str,
        explicit_token: Option<&str>,
        project_hint: Option<&Path>,
        timeout_ms_opt: Option<u64>,
    ) -> Result<Self, (i32, &'static str, String)> {
        let timeout_ms = timeout_ms_opt
            .or_else(|| {
                std::env::var("CODECLAW_IPC_TIMEOUT_MS")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .unwrap_or(30_000)
            .max(500);

        if target.starts_with("http://") || target.starts_with("https://") {
            let token = explicit_token.unwrap_or("").to_string();
            return Ok(Self {
                endpoint: target.to_string(),
                token,
                pid: None,
                timeout_ms,
            });
        }

        let instances = discover_instances();
        if instances.is_empty() {
            return Err((
                3,
                "no_live_instance",
                "No live CodeClaw Studio/Player instances found. Launch `claw-studio` or `claw-player` first, or omit --attach for offline mode.".to_string(),
            ));
        }

        let chosen: InstanceDescriptor = if target.eq_ignore_ascii_case("auto") {
            let proj_str = project_hint
                .and_then(|p| std::fs::canonicalize(p).ok().or_else(|| Some(p.to_path_buf())))
                .map(|p| p.display().to_string());
            let cwd = std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            proj_str
                .as_deref()
                .and_then(|ps| {
                    instances.iter().find(|d| {
                        d.project_root
                            .as_deref()
                            .map(|pr| pr.eq_ignore_ascii_case(ps))
                            .unwrap_or(false)
                    })
                })
                .or_else(|| {
                    instances
                        .iter()
                        .find(|d| d.workspace.eq_ignore_ascii_case(&cwd))
                })
                .cloned()
                .unwrap_or_else(|| instances[0].clone())
        } else if let Ok(pid) = target.parse::<u32>() {
            instances
                .into_iter()
                .find(|d| d.pid == pid)
                .ok_or_else(|| (3, "instance_not_found", format!("No live instance with PID {pid}")))?
        } else {
            return Err((
                2,
                "invalid_attach_target",
                format!("Invalid --attach value '{target}'. Use 'auto', a PID, or an http://.../rpc URL."),
            ));
        };

        Ok(Self {
            endpoint: chosen.endpoint,
            token: explicit_token
                .map(|t| t.to_string())
                .unwrap_or(chosen.token),
            pid: Some(chosen.pid),
            timeout_ms,
        })
    }

    pub fn call(&self, method: &str, params: Value) -> Result<Value, (i32, &'static str, String)> {
        let req_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        });

        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(self.timeout_ms))
            .build();
        let mut req = agent.post(&self.endpoint);
        if !self.token.is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", self.token));
        }

        let resp = req.send_json(req_body).map_err(|e| {
            (
                4,
                "ipc_error",
                format!("IPC request to {} failed: {e}", self.endpoint),
            )
        })?;

        let json: Value = resp
            .into_json()
            .map_err(|e| (4, "ipc_bad_json", format!("Invalid JSON-RPC response: {e}")))?;

        if let Some(err) = json.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("Unknown RPC error")
                .to_string();
            return Err((1, "rpc_error", msg));
        }

        Ok(json.get("result").cloned().unwrap_or(Value::Null))
    }
}
