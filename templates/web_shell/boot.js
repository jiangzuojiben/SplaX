// SplaX WebGPU Bootloader (`boot.js`)
// Streams `game.splaxpak`, initializes the Luau WASM sidecar bridge (`luau_bridge.js`),
// verifies `navigator.gpu`, and launches `splax_player_web.wasm`.

import initWasm, { start_web_player } from "./splax_player_web.js";
import { installLuauBridge } from "./luau_bridge.js";

const overlay = document.getElementById("overlay");
const barFill = document.getElementById("bar-fill");
const statusEl = document.getElementById("status");
const errorCard = document.getElementById("error-card");
const errorTitle = document.getElementById("error-title");
const errorMsg = document.getElementById("error-msg");
const hudBadge = document.getElementById("hud-badge");
const canvas = document.getElementById("splax-canvas");

function setProgress(pct, label) {
  if (barFill) barFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (statusEl && label) statusEl.textContent = label;
}

function showFatalError(title, detail) {
  if (overlay) overlay.classList.remove("hidden");
  if (errorTitle) errorTitle.textContent = title;
  if (errorMsg) errorMsg.textContent = detail;
  if (errorCard) errorCard.style.display = "block";
  if (statusEl) statusEl.style.display = "none";
  window.__splaxLastError = `${title}: ${detail}`;
  console.error("[SplaX WebGPU]", title, detail);
}

window.__splaxOnReady = () => {
  setProgress(100, "Running");
  if (overlay) overlay.classList.add("hidden");
  if (canvas) canvas.focus();
  if (hudBadge && window.__splaxTelemetry) {
    const t = window.__splaxTelemetry;
    hudBadge.textContent = `SplaX ${t.backend || "WebGPU"} · ${t.splats || 0} splats`;
  }
};

window.__splaxOnError = (msg) => {
  showFatalError("Runtime Error", String(msg));
};

async function fetchWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} while fetching ${url}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress(1.0);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress(Math.min(1.0, received / total));
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

function tryActivateLiteFallback(cfg, reason) {
  if (!cfg.fallback_lite_preview || !window.SplaXLite || !window.__SPLAX_LITE_SCENE__) {
    return false;
  }
  try {
    const player = window.SplaXLite.createPlayer({
      canvas,
      scenePayload: window.__SPLAX_LITE_SCENE__,
      backgroundHex: cfg.background_hex || "#0d1117",
      pixelScale: cfg.fallback_pixel_scale || 2,
      autoRotate: true,
      onReady: (telemetry) => {
        if (overlay) overlay.classList.add("hidden");
        if (hudBadge) {
          hudBadge.textContent = `SplaX Lite Fallback (${telemetry.backend}) · ${telemetry.splats} splats · 建议用 Chrome/Safari 打开完整 WebGPU`;
        }
        window.__splaxTelemetry = {
          ready: true,
          fallback: true,
          reason,
          ...telemetry,
        };
      },
    });
    window.__splaxLiteFallbackPlayer = player;
    let dragging = false, lx = 0, ly = 0;
    canvas.addEventListener("pointerdown", (e) => { dragging = true; lx = e.clientX; ly = e.clientY; });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      player.orbit(e.clientX - lx, e.clientY - ly);
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); player.zoom(e.deltaY > 0 ? 1.08 : 0.92); }, { passive: false });
    return true;
  } catch (err) {
    console.warn("[SplaX] Lite fallback failed:", err);
    return false;
  }
}

async function boot() {
  const cfg = window.__SPLAX_BOOT_CONFIG || {};
  const pakName = cfg.pak_name || "game.splaxpak";

  if (typeof navigator.gpu?.requestAdapter !== "function") {
    if (tryActivateLiteFallback(cfg, "navigator.gpu unavailable")) {
      return;
    }
    showFatalError(
      "WebGPU Not Supported in This Browser",
      "SplaX requires WebGPU (Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled) and a hardware GPU."
    );
    return;
  }

  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      if (tryActivateLiteFallback(cfg, "WebGPU adapter unavailable")) {
        return;
      }
      showFatalError(
        "No WebGPU GPU Adapter Available",
        "Your browser supports WebGPU, but no compatible hardware adapter could be acquired. Check browser hardware acceleration settings."
      );
      return;
    }

    setProgress(15, "Initializing Luau WASM sidecar...");
    const luauMode = await installLuauBridge({
      wasmUrl: cfg.has_luau_wasm ? "./luau_vm.wasm" : null,
    });
    console.info("[SplaX] Script sidecar mode:", luauMode);

    setProgress(30, "Loading SplaX WebGPU WASM...");
    const [_, pakBytes] = await Promise.all([
      initWasm("./splax_player_web_bg.wasm"),
      fetchWithProgress(`./${pakName}`, (f) => {
        setProgress(35 + Math.round(f * 55), `Downloading ${pakName} (${Math.round(f * 100)}%)...`);
      }),
    ]);

    setProgress(95, "Starting WebGPU renderer...");
    const bootJson = JSON.stringify({
      free_orbit_camera: Boolean(cfg.free_orbit_camera),
      quality_tier: cfg.quality_tier || "medium",
      dev_telemetry: Boolean(cfg.dev_telemetry),
    });
    start_web_player("splax-canvas", pakBytes, bootJson);
  } catch (err) {
    showFatalError("Startup Failed", err?.message || String(err));
  }
}

boot();
