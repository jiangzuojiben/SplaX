// Xiaohongshu MiniTool Boot Entry (`app.js`) — strict CSP, zero inline scripts, zero network.
(function (root) {
  "use strict";

  var cfg = root.__SPLAX_BOOT_CONFIG || {};
  var canvas = document.getElementById("splax-canvas");
  var scoreBadge = document.getElementById("score-badge");
  var toastEl = document.getElementById("status-toast");
  var btnInteract = document.getElementById("btn-interact");
  var btnPixel = document.getElementById("btn-pixel");
  var btnRotate = document.getElementById("btn-rotate");
  var btnReset = document.getElementById("btn-reset");

  var toastTimer = null;
  function showToast(text) {
    if (!toastEl) return;
    toastEl.textContent = String(text);
    toastEl.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.add("hidden");
    }, 1800);
  }

  var bridge = root.SplaXXhsBridge;
  var savedState = bridge.storage.get("session", { pixelScale: cfg.pixel_scale || 2, taps: 0 });
  var pixelScale = Number(savedState.pixelScale || cfg.pixel_scale || 2);
  var taps = Number(savedState.taps || 0);

  if (btnPixel) btnPixel.textContent = "像素 x" + pixelScale;

  var player = root.SplaXLite.createPlayer({
    canvas: canvas,
    scenePayload: root.__SPLAX_LITE_SCENE__,
    backgroundHex: cfg.background_hex || "#0d1117",
    pixelScale: pixelScale,
    autoRotate: true,
    storage: bridge.storage,
    onUiSetText: function (_id, text) {
      if (scoreBadge) scoreBadge.textContent = text;
    },
    onReady: function (telemetry) {
      if (scoreBadge && scoreBadge.textContent === "SplaX Lite") {
        scoreBadge.textContent = telemetry.backend + " · " + telemetry.splats + " splats";
      }
      root.__splaxXhsReady = true;
    }
  });

  bridge.bindGestures(canvas, player);

  if (btnInteract) {
    btnInteract.addEventListener("click", function () {
      taps += 1;
      player.emitBus("score.add", { amount: 10 });
      bridge.storage.set("session", { pixelScale: pixelScale, taps: taps });
      showToast("互动 +10 (累计 " + taps + " 次)");
    });
  }

  if (btnPixel) {
    btnPixel.addEventListener("click", function () {
      pixelScale = (pixelScale % 4) + 1;
      player.setPixelScale(pixelScale);
      btnPixel.textContent = "像素 x" + pixelScale;
      bridge.storage.set("session", { pixelScale: pixelScale, taps: taps });
      showToast("像素倍率 x" + pixelScale);
    });
  }

  if (btnRotate) {
    btnRotate.addEventListener("click", function () {
      var rotating = player.toggleAutoRotate();
      btnRotate.textContent = rotating ? "暂停旋转" : "自动旋转";
    });
  }

  if (btnReset) {
    btnReset.addEventListener("click", function () {
      player.resetCamera();
      showToast("视角已重置");
    });
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
