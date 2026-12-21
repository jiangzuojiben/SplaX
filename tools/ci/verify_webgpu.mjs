#!/usr/bin/env node
/**
 * SplaX WebGPU headless smoke verification script (Playwright + Chromium).
 *
 * Serves an exported `splax build --target web` directory over localhost HTTP,
 * launches headless Chromium with WebGPU enabled (native GPU locally or
 * SwiftShader software Vulkan/ANGLE in GPU-less CI), waits for
 * `window.__splaxTelemetry.ready === true` and rendered frames >= minFrames,
 * asserts zero runtime errors, and captures a PNG screenshot.
 *
 * Usage:
 *   node tools/ci/verify_webgpu.mjs --dir dist/web --screenshot webgpu_smoke.png [--software] [--min-frames 5] [--timeout-ms 45000]
 */

import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import http from "node:http";
import path from "node:path";
import process from "node:process";

function parseArgs(argv) {
  const opts = {
    dir: "dist/web",
    screenshot: "webgpu_smoke.png",
    software: false,
    minFrames: 5,
    timeoutMs: 45000,
    requireLuau: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--dir" && argv[i + 1]) opts.dir = argv[++i];
    else if (a === "--screenshot" && argv[i + 1]) opts.screenshot = argv[++i];
    else if (a === "--software") opts.software = true;
    else if (a === "--require-luau") opts.requireLuau = true;
    else if (a === "--check-scene") opts.checkScene = true;
    else if (a === "--min-frames" && argv[i + 1]) opts.minFrames = Number(argv[++i]);
    else if (a === "--timeout-ms" && argv[i + 1]) opts.timeoutMs = Number(argv[++i]);
  }
  return opts;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
  ".splaxpak": "application/octet-stream",
};

function startStaticServer(rootDir) {
  const absRoot = path.resolve(rootDir);
  if (!fs.existsSync(absRoot) || !fs.statSync(absRoot).isDirectory()) {
    throw new Error(`Web export directory does not exist: ${absRoot}`);
  }
  const server = http.createServer((req, res) => {
    const reqUrl = (req.url || "/").split("?")[0];
    const rel = reqUrl === "/" ? "index.html" : reqUrl.replace(/^\/+/, "");
    const target = path.resolve(absRoot, rel);
    if (!target.startsWith(absRoot) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
      res.writeHead(404);
      res.end("404 Not Found");
      return;
    }
    const ext = path.extname(target).toLowerCase();
    const acceptGz = String(req.headers["accept-encoding"] || "").includes("gzip");
    const gzPath = `${target}.gz`;
    const useGz = acceptGz && fs.existsSync(gzPath);
    const headers = {
      "Content-Type": MIME[ext] || "application/octet-stream",
      "Cache-Control": "no-cache",
    };
    if (useGz) headers["Content-Encoding"] = "gzip";
    res.writeHead(200, headers);
    fs.createReadStream(useGz ? gzPath : target).pipe(res);
  });
  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function main() {
  const opts = parseArgs(process.argv);
  const { chromium } = await import("playwright");
  const { server, url } = await startStaticServer(opts.dir);
  console.log(`[verify_webgpu] Serving ${path.resolve(opts.dir)} at ${url}`);

  const launchArgs = [
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan,UseSkiaRenderer",
    "--disable-gpu-sandbox",
  ];
  if (opts.software) {
    // ANGLE alone does not select the Vulkan implementation used by the
    // compositor. A missing system ICD otherwise breaks swap-chain sharing.
    launchArgs.push("--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
      "--use-vulkan=swiftshader", "--use-webgpu-adapter=swiftshader");
  }

  let browser;
  const pageErrors = [];
  const gpuErrors = new Set();
  try {
    browser = await chromium.launch({ channel: "chromium", headless: true, args: launchArgs });
    const context = await browser.newContext({ viewport: { width: 1280, height: 720 } });
    const page = await context.newPage();
    // The player's frame counter counts submissions. Wait for GPU completion
    // as well, especially with asynchronous SwiftShader rendering.
    await page.addInitScript(() => {
      if (!globalThis.GPUAdapter) return;
      const requestDevice = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (...args) {
        const device = await requestDevice.apply(this, args);
        globalThis.__smokeQueue = device.queue;
        device.lost.then(info => {
          globalThis.__splaxLastError = `WebGPU device lost: ${info.reason} ${info.message}`;
          console.error(globalThis.__splaxLastError);
        });
        device.addEventListener("uncapturederror", e => {
          globalThis.__splaxLastError = e.error.message;
        });
        return device;
      };
    });

    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("console", (msg) => {
      const txt = msg.text();
      if (/Error while parsing WGSL|Invalid CommandBuffer/.test(txt)) gpuErrors.add(txt);
      if (txt.includes("SplaX") || msg.type() === "error" || msg.type() === "warning") {
        console.log(`[browser:${msg.type()}] ${txt}`);
      }
    });

    await page.goto(url, { waitUntil: "domcontentloaded" });

    const deadline = Date.now() + opts.timeoutMs;
    let telemetry = null;
    let lastErr = null;
    while (Date.now() < deadline) {
      const state = await page.evaluate(() => ({
        telemetry: globalThis.__splaxTelemetry || null,
        lastError: globalThis.__splaxLastError || null,
        hasGpu: typeof navigator !== "undefined" && Boolean(navigator.gpu),
      }));
      if (state.lastError) {
        lastErr = state.lastError;
        break;
      }
      if (state.telemetry && state.telemetry.ready && state.telemetry.frames >= opts.minFrames) {
        telemetry = state.telemetry;
        break;
      }
      await new Promise((r) => setTimeout(r, 250));
    }

    if (telemetry) {
      await page.evaluate(async (timeout) => {
        await Promise.race([
          (async () => {
            await globalThis.__smokeQueue.onSubmittedWorkDone();
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
          })(),
          new Promise((_, reject) => setTimeout(() => reject(Error("GPU presentation timeout")), timeout)),
        ]);
      }, opts.timeoutMs).catch(err => { lastErr = String(err); });
    }
    if (opts.screenshot) {
      await page.screenshot({ path: opts.screenshot, fullPage: false, timeout: opts.timeoutMs });
      console.log(`[verify_webgpu] Saved screenshot -> ${path.resolve(opts.screenshot)}`);
    }

    lastErr ||= await page.evaluate(() => globalThis.__splaxLastError);
    if (lastErr) {
      throw new Error(`Runtime __splaxLastError reported: ${lastErr}`);
    }
    if (!telemetry) {
      throw new Error(
        `Timed out after ${opts.timeoutMs}ms waiting for __splaxTelemetry.ready && frames >= ${opts.minFrames}`
      );
    }
    if (pageErrors.length > 0) {
      throw new Error(`Uncaught browser page errors: ${pageErrors.join(" | ")}`);
    }
    if (gpuErrors.size > 0) {
      throw new Error(`WebGPU validation errors: ${[...gpuErrors].join(" | ")}`);
    }
    if (opts.requireLuau && !String(telemetry.scriptBackend || "").toLowerCase().includes("web")) {
      throw new Error(`Expected Web Luau sidecar backend, got: ${telemetry.scriptBackend}`);
    }
    if (opts.checkScene) {
      if (telemetry.backend !== "BrowserWebGpu") throw Error("Expected BrowserWebGpu");
      execFileSync("python3", [fileURLToPath(new URL("./verify_scene.py", import.meta.url)), opts.screenshot],
        { stdio: "inherit" });
    }

    console.log("[verify_webgpu] PASS telemetry =", JSON.stringify(telemetry, null, 2));
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error("[verify_webgpu] FAIL:", err);
  process.exit(1);
});
