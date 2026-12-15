//! Pure-Rust standard ZIP archiver (using `flate2`) and Xiaohongshu (小红书) Builder Hub
//! Mini Tool static compliance auditor.
//!
//! Hard rules enforced for Xiaohongshu Builder Hub offline `.zip` bundles:
//! 1. Total ZIP size <= `max_zip_mb` (default 10 MiB hard limit; warns above `warn_zip_mb` = 2 MiB).
//! 2. Zero inline `<script>...</script>` (scripts must use `<script src="...">`) and zero inline `on*=` event handlers in `.html`.
//! 3. Zero dynamic code execution (`eval(`, `new Function`) in `.js`.
//! 4. Zero external URLs (`http://`, `https://`, `ws://`, `wss://`) and zero network calls (`fetch(`, `XMLHttpRequest`, `WebSocket`, `EventSource`, `sendBeacon`).

use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditIssue {
    pub rule: String,
    pub file: String,
    pub line: Option<usize>,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinitoolAuditReport {
    pub passed: bool,
    pub zip_bytes: u64,
    pub raw_bytes: u64,
    pub file_count: usize,
    pub file_sizes: BTreeMap<String, u64>,
    pub errors: Vec<AuditIssue>,
    pub warnings: Vec<AuditIssue>,
}

fn collect_relative_files(root: &Path, cur: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let mut entries: Vec<_> = std::fs::read_dir(cur)
        .map_err(|e| format!("Failed reading '{}': {e}", cur.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    entries.sort_by_key(|e| e.file_name());

    for ent in entries {
        let p = ent.path();
        if p.is_dir() {
            collect_relative_files(root, &p, out)?;
        } else if p.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap()
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            // Never recursively include output .zip inside itself
            if rel.ends_with(".zip") {
                continue;
            }
            out.push((rel, p));
        }
    }
    Ok(())
}

/// Write a standard Deflate-compressed ZIP archive from all files under `src_dir` (excluding `.zip`).
pub fn write_directory_to_zip(src_dir: &Path, out_zip: &Path) -> Result<(u64, u64, BTreeMap<String, u64>), String> {
    let mut files = Vec::new();
    collect_relative_files(src_dir, src_dir, &mut files)?;

    let mut buf: Vec<u8> = Vec::new();
    let mut central_dir: Vec<u8> = Vec::new();
    let mut raw_total = 0u64;
    let mut file_sizes = BTreeMap::new();

    for (rel, path) in &files {
        let data = std::fs::read(path)
            .map_err(|e| format!("Failed reading '{}' for ZIP: {e}", path.display()))?;
        raw_total += data.len() as u64;
        file_sizes.insert(rel.clone(), data.len() as u64);

        let mut crc = Crc::new();
        crc.update(&data);
        let crc32 = crc.sum();

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&data).map_err(|e| e.to_string())?;
        let deflated = enc.finish().map_err(|e| e.to_string())?;

        let (method, payload): (u16, &[u8]) = if deflated.len() < data.len() {
            (8, &deflated) // Deflate
        } else {
            (0, &data) // Store
        };

        let local_offset = buf.len() as u32;
        let name_bytes = rel.as_bytes();
        let name_len = name_bytes.len() as u16;
        let comp_len = payload.len() as u32;
        let uncomp_len = data.len() as u32;

        // Local File Header
        buf.extend_from_slice(&0x04034b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
        buf.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        buf.extend_from_slice(&0x5421u16.to_le_bytes()); // deterministic mod date
        buf.extend_from_slice(&crc32.to_le_bytes());
        buf.extend_from_slice(&comp_len.to_le_bytes());
        buf.extend_from_slice(&uncomp_len.to_le_bytes());
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(payload);

        // Central Directory Header
        central_dir.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        central_dir.extend_from_slice(&method.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0x5421u16.to_le_bytes());
        central_dir.extend_from_slice(&crc32.to_le_bytes());
        central_dir.extend_from_slice(&comp_len.to_le_bytes());
        central_dir.extend_from_slice(&uncomp_len.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = buf.len() as u32;
    let cd_size = central_dir.len() as u32;
    let entry_count = files.len() as u16;
    buf.extend_from_slice(&central_dir);

    // End of Central Directory Record
    buf.extend_from_slice(&0x06054b50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&entry_count.to_le_bytes());
    buf.extend_from_slice(&entry_count.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    if let Some(parent) = out_zip.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(out_zip, &buf)
        .map_err(|e| format!("Failed writing ZIP '{}': {e}", out_zip.display()))?;
    Ok((buf.len() as u64, raw_total, file_sizes))
}

fn contains_external_url(line: &str) -> Option<&'static str> {
    let lower = line.to_ascii_lowercase();
    for pat in ["https://", "http://", "wss://", "ws://"] {
        if lower.contains(pat) {
            return Some(pat);
        }
    }
    None
}

/// Audit a staged Xiaohongshu MiniTool directory and package it into `out_zip`.
pub fn audit_and_pack_xhs_minitool(
    bundle_dir: &Path,
    out_zip: &Path,
    max_zip_mb: f32,
    warn_zip_mb: f32,
) -> Result<MinitoolAuditReport, String> {
    let mut files = Vec::new();
    collect_relative_files(bundle_dir, bundle_dir, &mut files)?;

    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    let has_index = files.iter().any(|(rel, _)| rel == "index.html");
    if !has_index {
        errors.push(AuditIssue {
            rule: "xhs.entry_html".into(),
            file: "index.html".into(),
            line: None,
            detail: "Missing required root entry 'index.html'".into(),
        });
    }

    const INLINE_EVENTS: &[&str] = &[
        "onclick=",
        "onload=",
        "onerror=",
        "onchange=",
        "oninput=",
        "onsubmit=",
        "ontouchstart=",
        "onmousedown=",
        "onmouseover=",
    ];

    const FORBIDDEN_JS_PATTERNS: &[(&str, &str)] = &[
        ("eval(", "xhs.no_dynamic_eval"),
        ("new Function", "xhs.no_dynamic_eval"),
        ("fetch(", "xhs.no_network_access"),
        ("XMLHttpRequest", "xhs.no_network_access"),
        ("WebSocket", "xhs.no_network_access"),
        ("EventSource", "xhs.no_network_access"),
        ("sendBeacon", "xhs.no_network_access"),
    ];

    for (rel, path) in &files {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(ext.as_str(), "html" | "htm" | "js" | "mjs" | "css") {
            continue;
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed reading '{}' for audit: {e}", path.display()))?;

        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            // Skip pure single-line JS comments when checking URLs / patterns
            let is_comment = trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*');

            if !is_comment {
                if let Some(proto) = contains_external_url(line) {
                    // Allow standard XML/SVG namespace URIs if ever present, reject everything else
                    if !line.contains("http://www.w3.org/") {
                        errors.push(AuditIssue {
                            rule: "xhs.no_external_url".into(),
                            file: rel.clone(),
                            line: Some(line_no),
                            detail: format!("External URL scheme '{proto}' is prohibited in offline MiniTool sandbox"),
                        });
                    }
                }
            }

            if ext == "html" || ext == "htm" {
                let lower = line.to_ascii_lowercase();
                if lower.contains("<script") && !lower.contains("src=") {
                    errors.push(AuditIssue {
                        rule: "xhs.no_inline_script".into(),
                        file: rel.clone(),
                        line: Some(line_no),
                        detail: "Inline <script> tag without 'src' violates Xiaohongshu strict CSP".into(),
                    });
                }
                for ev in INLINE_EVENTS {
                    if lower.contains(ev) {
                        errors.push(AuditIssue {
                            rule: "xhs.no_inline_event".into(),
                            file: rel.clone(),
                            line: Some(line_no),
                            detail: format!("Inline HTML event handler '{ev}' violates strict CSP"),
                        });
                    }
                }
            }

            if (ext == "js" || ext == "mjs") && !is_comment {
                for &(pat, rule) in FORBIDDEN_JS_PATTERNS {
                    if line.contains(pat) {
                        errors.push(AuditIssue {
                            rule: rule.into(),
                            file: rel.clone(),
                            line: Some(line_no),
                            detail: format!("Prohibited API/pattern '{pat}' detected in offline MiniTool script"),
                        });
                    }
                }
            }
        }
    }

    let (zip_bytes, raw_bytes, file_sizes) = write_directory_to_zip(bundle_dir, out_zip)?;
    let max_bytes = (max_zip_mb.max(0.1) * 1024.0 * 1024.0) as u64;
    let warn_bytes = (warn_zip_mb.max(0.1) * 1024.0 * 1024.0) as u64;

    if zip_bytes > max_bytes {
        errors.push(AuditIssue {
            rule: "xhs.zip_size_limit".into(),
            file: out_zip
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("bundle.zip")
                .to_string(),
            line: None,
            detail: format!(
                "ZIP size {:.2} MiB exceeds hard limit {:.2} MiB",
                zip_bytes as f64 / (1024.0 * 1024.0),
                max_zip_mb
            ),
        });
    } else if zip_bytes > warn_bytes {
        warnings.push(AuditIssue {
            rule: "xhs.zip_size_recommended".into(),
            file: out_zip
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("bundle.zip")
                .to_string(),
            line: None,
            detail: format!(
                "ZIP size {:.2} MiB exceeds recommended {:.2} MiB for instant open; consider lowering max_splats",
                zip_bytes as f64 / (1024.0 * 1024.0),
                warn_zip_mb
            ),
        });
    }

    Ok(MinitoolAuditReport {
        passed: errors.is_empty(),
        zip_bytes,
        raw_bytes,
        file_count: files.len(),
        file_sizes,
        errors,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xhs_audit_rejects_inline_script_eval_and_external_urls_and_passes_clean_bundle() {
        let tmp = std::env::temp_dir().join(format!("splax_xhs_audit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let bad_dir = tmp.join("bad");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(
            bad_dir.join("index.html"),
            "<!doctype html><script>alert(1)</script><button onclick=\"x()\"></button>",
        )
        .unwrap();
        std::fs::write(
            bad_dir.join("app.js"),
            "const f = new Function('return 1'); fetch('https://example.com/a');",
        )
        .unwrap();

        let bad_rep =
            audit_and_pack_xhs_minitool(&bad_dir, &tmp.join("bad.zip"), 10.0, 2.0).unwrap();
        assert!(!bad_rep.passed);
        let rules: Vec<&str> = bad_rep.errors.iter().map(|e| e.rule.as_str()).collect();
        assert!(rules.contains(&"xhs.no_inline_script"));
        assert!(rules.contains(&"xhs.no_inline_event"));
        assert!(rules.contains(&"xhs.no_dynamic_eval"));
        assert!(rules.contains(&"xhs.no_network_access"));
        assert!(rules.contains(&"xhs.no_external_url"));

        let ok_dir = tmp.join("ok");
        std::fs::create_dir_all(&ok_dir).unwrap();
        std::fs::write(
            ok_dir.join("index.html"),
            "<!doctype html><html><body><canvas id=\"c\"></canvas><script src=\"./app.js\"></script></body></html>",
        )
        .unwrap();
        std::fs::write(ok_dir.join("app.js"), "\"use strict\"; console.log('ok');").unwrap();

        let ok_zip = tmp.join("ok.zip");
        let ok_rep = audit_and_pack_xhs_minitool(&ok_dir, &ok_zip, 10.0, 2.0).unwrap();
        assert!(ok_rep.passed, "unexpected errors: {:?}", ok_rep.errors);
        assert!(ok_zip.is_file());
        let zip_raw = std::fs::read(&ok_zip).unwrap();
        assert_eq!(&zip_raw[0..4], b"PK\x03\x04");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
