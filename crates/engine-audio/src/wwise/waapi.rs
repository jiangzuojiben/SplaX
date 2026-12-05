/// Lightweight HTTP JSON-RPC client for Audiokinetic Wwise Authoring API (WAAPI, default `http://127.0.0.1:8080/waapi`).
/// Uses workspace's optional `ureq` behind the `waapi` Cargo feature so shipping `splax-player` binaries stay lean (zero HTTP client).
pub struct WaapiClient {
    pub endpoint: String,
    pub timeout_ms: u64,
}

impl Default for WaapiClient {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8080/waapi".to_string(),
            timeout_ms: 600,
        }
    }
}

impl WaapiClient {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            timeout_ms: 600,
        }
    }

    /// Call any WAAPI URI (e.g. `"ak.wwise.core.getInfo"`, `"ak.wwise.core.object.get"`).
    #[cfg(feature = "waapi")]
    pub fn call(
        &self,
        uri: &str,
        args: serde_json::Value,
        options: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        use std::time::Duration;
        let payload = serde_json::json!({
            "uri": uri,
            "args": args,
            "options": options,
        });
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(self.timeout_ms.clamp(100, 10_000)))
            .build();
        let resp = agent
            .post(&self.endpoint)
            .set("Content-Type", "application/json")
            .send_json(payload)
            .map_err(|e| format!("WAAPI request to '{}' ({uri}) failed: {e}", self.endpoint))?;
        resp.into_json::<serde_json::Value>()
            .map_err(|e| format!("Failed to parse WAAPI JSON response: {e}"))
    }

    #[cfg(not(feature = "waapi"))]
    pub fn call(
        &self,
        uri: &str,
        _args: serde_json::Value,
        _options: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        Err(format!(
            "WAAPI HTTP client ('{uri}') is disabled in this build (compile with `engine-audio/waapi` feature)"
        ))
    }

    /// Query basic Wwise Authoring version & session info (`ak.wwise.core.getInfo`).
    pub fn get_info(&self) -> Result<serde_json::Value, String> {
        self.call(
            "ak.wwise.core.getInfo",
            serde_json::json!({}),
            serde_json::json!({}),
        )
    }
}
