// Xiaohongshu (小红书) Builder Hub MiniTool Bridge (`xhs_bridge.js`)
// Adapts `window.xhs` Storage API (JSON-only, <= 1 MiB per key, <= 10 MiB total)
// with transparent localStorage fallback for desktop browser preview.

(function (root) {
  "use strict";

  var MAX_KEY_BYTES = 1024 * 1024;
  var PREFIX = "splax_xhs::";
  var memCache = {};

  function hasXhsStorage() {
    return (
      typeof root.xhs === "object" &&
      root.xhs !== null &&
      typeof root.xhs.setStorage === "function" &&
      typeof root.xhs.getStorage === "function"
    );
  }

  function safeSet(key, value) {
    var fullKey = PREFIX + String(key);
    var jsonStr = JSON.stringify(value);
    if (jsonStr.length > MAX_KEY_BYTES) {
      return false;
    }
    memCache[fullKey] = jsonStr;
    if (hasXhsStorage()) {
      try {
        root.xhs.setStorage({ key: fullKey, data: jsonStr });
        return true;
      } catch (_e) {
        return false;
      }
    }
    try {
      if (root.localStorage) root.localStorage.setItem(fullKey, jsonStr);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function safeGet(key, fallback) {
    var fullKey = PREFIX + String(key);
    if (Object.prototype.hasOwnProperty.call(memCache, fullKey)) {
      try { return JSON.parse(memCache[fullKey]); } catch (_e) { return fallback; }
    }
    if (hasXhsStorage()) {
      try {
        var res = root.xhs.getStorage({ key: fullKey });
        var raw = res && typeof res === "object" && "data" in res ? res.data : res;
        if (typeof raw === "string") {
          memCache[fullKey] = raw;
          return JSON.parse(raw);
        }
      } catch (_e) {
        return fallback;
      }
    }
    try {
      var ls = root.localStorage ? root.localStorage.getItem(fullKey) : null;
      if (typeof ls === "string") {
        memCache[fullKey] = ls;
        return JSON.parse(ls);
      }
    } catch (_e) {
      return fallback;
    }
    return fallback;
  }

  function bindGestures(canvas, player) {
    var dragging = false;
    var lastX = 0, lastY = 0;
    var lastPinch = 0;
    var lastTapMs = 0;

    canvas.addEventListener("pointerdown", function (ev) {
      dragging = true;
      lastX = ev.clientX;
      lastY = ev.clientY;
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(ev.pointerId); } catch (_e) {}
      }
    });

    canvas.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      var dx = ev.clientX - lastX;
      var dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      player.orbit(dx, dy);
    });

    canvas.addEventListener("pointerup", function () { dragging = false; });
    canvas.addEventListener("pointercancel", function () { dragging = false; });

    canvas.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      player.zoom(ev.deltaY > 0 ? 1.08 : 0.92);
    }, { passive: false });

    canvas.addEventListener("touchstart", function (ev) {
      if (ev.touches.length === 2) {
        dragging = false;
        lastPinch = Math.hypot(
          ev.touches[0].clientX - ev.touches[1].clientX,
          ev.touches[0].clientY - ev.touches[1].clientY
        );
      } else if (ev.touches.length === 1) {
        var now = Date.now();
        if (now - lastTapMs < 280) {
          player.resetCamera();
        }
        lastTapMs = now;
      }
    }, { passive: true });

    canvas.addEventListener("touchmove", function (ev) {
      if (ev.touches.length === 2 && lastPinch > 0) {
        var d = Math.hypot(
          ev.touches[0].clientX - ev.touches[1].clientX,
          ev.touches[0].clientY - ev.touches[1].clientY
        );
        if (d > 4) {
          player.zoom(lastPinch / d);
          lastPinch = d;
        }
      }
    }, { passive: true });
  }

  root.SplaXXhsBridge = {
    isXhsContainer: hasXhsStorage,
    storage: { get: safeGet, set: safeSet },
    bindGestures: bindGestures
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
