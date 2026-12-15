#!/usr/bin/env node
/**
 * Device-free verification for Xiaohongshu MiniTool, Bilibili MiniGame, and Bilibili H5.
 *
 * 1. Xiaohongshu MiniTool (`--xhs`):
 *    - Serves the exported `bundle/` directory with STRICT offline CSP headers:
 *      `default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'none'`
 *    - Emulates mobile portrait viewport (390x844, DPR 2) + Mock `window.xhs` Storage API.
 *    - Asserts zero CSP violations, zero page errors, WebGL2/Canvas2D frames >= 3,
 *      AOT Luau `score.add` interaction updates HUD & persists JSON to `window.xhs.setStorage`.
 *
 * 2. Bilibili MiniGame (`--bili-mini`):
 *    - Loads `game.json` (validates `androidHighPerformance+` & `iOSHighPerformance+`) and
 *      runs `game.js` in a DOM-less `globalThis.bl` Mock sandbox inside Chromium.
 *    - Asserts zero errors, `window.__splaxBiliMiniReady === true`, frames >= 3.
 *
 * 3. Bilibili H5 (`--bili-h5`):
 *    - Forces `navigator.gpu = undefined` (simulating in-app WebView without WebGPU) + `?demo=1`.
 *    - Asserts automatic SplaX Lite fallback activates (`__splaxTelemetry.fallback === true`)
 *      and simulated live danmaku event triggers cleanly.
 *
 * Usage:
 *   node tools/ci/verify_platforms_web.mjs --xhs <dir> --bili-mini <dir> --bili-h5 <dir> [--out-dir <dir>] [--software]
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import process from "node:process";

function parseArgs(argv) {
  const opts = {
    xhs: null,
    biliMini: null,
    biliH5: null,
    outDir: ".",
    software: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--xhs" && argv[i + 1]) opts.xhs = argv[++i];
    else if (a === "--bili-mini" && argv[i + 1]) opts.biliMini = argv[++i];
    else if (a === "--bili-h5" && argv[i + 1]) opts.biliH5 = argv[++i];
    else if (a === "--out-dir" && argv[i + 1]) opts.outDir = argv[++i];
    else if (a === "--software") opts.software = true;
  }
  return opts;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
  ".splaxpak": "application/octet-stream",
};

function startServer(rootDir, extraHeaders = {}, customRoutes = {}) {
  const absRoot = path.resolve(rootDir);
  const server = http.createServer((req, res) => {
    const reqPath = (req.url || "/").split("?")[0];
    if (customRoutes[reqPath]) {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", ...extraHeaders });
      res.end(customRoutes[reqPath]);
      return;
    }
    const rel = reqPath === "/" ? "index.html" : reqPath.replace(/^\/+/, "");
    const target = path.resolve(absRoot, rel);
    if (!target.startsWith(absRoot) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const ext = path.extname(target).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME[ext] || "application/octet-stream",
      "Cache-Control": "no-cache",
      ...extraHeaders,
    });
    fs.createReadStream(target).pipe(res);
  });
  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      resolve({ server, url: `http://127.0.0.1:${server.address().port}/` });
    });
  });
}

async function verifyXhs(browser, xhsDir, outDir) {
  const bundleDir = fs.existsSync(path.join(xhsDir, "bundle", "index.html"))
    ? path.join(xhsDir, "bundle")
    : xhsDir;
  const csp = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'none'; img-src 'self' data:;";
  const { server, url } = await startServer(bundleDir, { "Content-Security-Policy": csp });
  const errors = [];
  const cspViolations = [];
  try {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
    const page = await ctx.newPage();
    await page.addInitScript(() => {
      const store = {};
      window.__xhsMockStore = store;
      window.xhs = {
        setStorage: ({ key, data }) => { store[key] = String(data); },
        getStorage: ({ key }) => ({ data: store[key] }),
      };
      document.addEventListener("securitypolicyviolation", (e) => {
        window.__cspViolations = window.__cspViolations || [];
        window.__cspViolations.push(`${e.violatedDirective}:${e.blockedURI}`);
      });
    });
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });

    await page.goto(url, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => globalThis.__splaxLiteTelemetry?.ready && globalThis.__splaxLiteTelemetry.frames >= 3, null, { timeout: 20000 });

    // Trigger AOT Luau interaction button (`score.add`)
    await page.click("#btn-interact");
    await page.waitForTimeout(250);
    const result = await page.evaluate(() => ({
      telemetry: globalThis.__splaxLiteTelemetry,
      scoreText: document.getElementById("score-badge")?.textContent || "",
      xhsStore: window.__xhsMockStore,
      csp: window.__cspViolations || [],
    }));
    cspViolations.push(...result.csp);

    const shot = path.join(outDir, "xhs_minitool_smoke.png");
    await page.screenshot({ path: shot });
    if (errors.length) throw new Error(`XHS errors: ${errors.join(" | ")}`);
    if (cspViolations.length) throw new Error(`XHS CSP violations: ${cspViolations.join(" | ")}`);
    if (!result.scoreText.includes("SCORE: 10")) {
      throw new Error(`Expected AOT Luau score update 'SCORE: 10', got '${result.scoreText}'`);
    }
    if (!result.xhsStore["splax_xhs::session"]) {
      throw new Error("Expected window.xhs.setStorage to persist 'splax_xhs::session'");
    }
    console.log("[verify_xhs] PASS:", JSON.stringify({ telemetry: result.telemetry, scoreText: result.scoreText, shot }));
    await ctx.close();
  } finally {
    server.close();
  }
}

async function verifyBiliMini(browser, biliDir, outDir) {
  const gameJson = JSON.parse(fs.readFileSync(path.join(biliDir, "game.json"), "utf-8"));
  if (!gameJson["androidHighPerformance+"] || !gameJson["iOSHighPerformance+"]) {
    throw new Error("Bilibili game.json missing androidHighPerformance+ / iOSHighPerformance+");
  }
  const harnessHtml = `<!doctype html><html><body style="margin:0;background:#000">
    <script src="./boot_config.js"></script>
    <script src="./scene_data.js"></script>
    <script src="./luau_aot_bundle.js"></script>
    <script src="./bl_adapter.js"></script>
    <script src="./splax_lite_webgl.js"></script>
    <script src="./game.js"></script>
  </body></html>`;
  const { server, url } = await startServer(biliDir, {}, { "/__bili_harness.html": harnessHtml });
  const errors = [];
  try {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
    const page = await ctx.newPage();
    await page.addInitScript(() => {
      const store = {};
      window.__blStore = store;
      window.bl = {
        createCanvas: () => {
          const c = document.createElement("canvas");
          c.style.cssText = "width:100vw;height:100vh;display:block;image-rendering:pixelated;";
          document.body.appendChild(c);
          return c;
        },
        getSystemInfoSync: () => ({ windowWidth: 390, windowHeight: 844, pixelRatio: 2 }),
        getStorageSync: (k) => store[k] || "",
        setStorageSync: (k, v) => { store[k] = String(v); },
        onTouchStart: () => {},
        onTouchMove: () => {},
        onTouchEnd: () => {},
      };
    });
    page.on("pageerror", (e) => errors.push(String(e)));

    await page.goto(`${url}__bili_harness.html`, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => globalThis.__splaxBiliMiniReady && globalThis.__splaxLiteTelemetry?.frames >= 3, null, { timeout: 20000 });
    const telemetry = await page.evaluate(() => globalThis.__splaxLiteTelemetry);
    const shot = path.join(outDir, "bilibili_minigame_smoke.png");
    await page.screenshot({ path: shot });
    if (errors.length) throw new Error(`Bilibili MiniGame errors: ${errors.join(" | ")}`);
    console.log("[verify_bili_mini] PASS:", JSON.stringify({ appId: gameJson.appId, telemetry, shot }));
    await ctx.close();
  } finally {
    server.close();
  }
}

async function verifyBiliH5(browser, h5Dir, outDir) {
  const { server, url } = await startServer(h5Dir);
  const errors = [];
  try {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
    const page = await ctx.newPage();
    // Simulate in-app WebView without WebGPU to verify graceful Lite fallback + live danmaku demo
    await page.addInitScript(() => {
      Object.defineProperty(navigator, "gpu", { value: undefined, configurable: true });
    });
    page.on("pageerror", (e) => errors.push(String(e)));

    await page.goto(`${url}?demo=1`, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => globalThis.__splaxTelemetry?.ready && globalThis.__splaxTelemetry?.fallback === true && globalThis.__splaxLastLiveEvent,
      null,
      { timeout: 20000 }
    );
    const info = await page.evaluate(() => ({
      telemetry: globalThis.__splaxTelemetry,
      lastLiveEvent: globalThis.__splaxLastLiveEvent,
    }));
    const shot = path.join(outDir, "bilibili_h5_fallback_smoke.png");
    await page.screenshot({ path: shot });
    if (errors.length) throw new Error(`Bilibili H5 errors: ${errors.join(" | ")}`);
    console.log("[verify_bili_h5] PASS:", JSON.stringify({ ...info, shot }));
    await ctx.close();
  } finally {
    server.close();
  }
}

async function main() {
  const opts = parseArgs(process.argv);
  fs.mkdirSync(opts.outDir, { recursive: true });
  const { chromium } = await import("playwright");
  const args = ["--disable-gpu-sandbox"];
  if (opts.software) args.push("--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader");
  const browser = await chromium.launch({ headless: true, args });
  try {
    if (opts.xhs) await verifyXhs(browser, opts.xhs, opts.outDir);
    if (opts.biliMini) await verifyBiliMini(browser, opts.biliMini, opts.outDir);
    if (opts.biliH5) await verifyBiliH5(browser, opts.biliH5, opts.outDir);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error("[verify_platforms_web] FAIL:", err);
  process.exit(1);
});
