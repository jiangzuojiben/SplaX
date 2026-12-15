// Bilibili Mini Game (`bl` Runtime) Adapter (`bl_adapter.js`)
// Bridges DOM-less `bl` APIs (createCanvas, touch events, storage, system info) to SplaXLite.

(function (root) {
  "use strict";

  var bl = typeof root.bl !== "undefined" ? root.bl : null;

  function createMainCanvas() {
    if (bl && typeof bl.createCanvas === "function") {
      return bl.createCanvas();
    }
    if (typeof document !== "undefined" && document.getElementById) {
      var existing = document.getElementById("splax-canvas");
      if (existing) return existing;
      var c = document.createElement("canvas");
      c.id = "splax-canvas";
      c.style.width = "100vw";
      c.style.height = "100vh";
      c.style.display = "block";
      document.body.appendChild(c);
      return c;
    }
    throw new Error("No bl.createCanvas() or DOM canvas available");
  }

  function getViewportSize(canvas) {
    if (bl && typeof bl.getSystemInfoSync === "function") {
      var info = bl.getSystemInfoSync() || {};
      var dpr = Math.min(2, Number(info.pixelRatio || 1));
      var w = Math.max(64, Math.floor(Number(info.windowWidth || 390) * dpr));
      var h = Math.max(64, Math.floor(Number(info.windowHeight || 844) * dpr));
      return { width: w, height: h };
    }
    var cw = (canvas && (canvas.clientWidth || canvas.width)) || 390;
    var ch = (canvas && (canvas.clientHeight || canvas.height)) || 844;
    var r = Math.min(2, typeof root.devicePixelRatio === "number" ? root.devicePixelRatio : 1);
    return { width: Math.floor(cw * r), height: Math.floor(ch * r) };
  }

  function createStorage() {
    var PREFIX = "splax_bili::";
    return {
      get: function (key, fallback) {
        var k = PREFIX + String(key);
        if (bl && typeof bl.getStorageSync === "function") {
          try {
            var raw = bl.getStorageSync(k);
            return raw ? JSON.parse(raw) : fallback;
          } catch (_e) {
            return fallback;
          }
        }
        try {
          var v = root.localStorage ? root.localStorage.getItem(k) : null;
          return v ? JSON.parse(v) : fallback;
        } catch (_e) {
          return fallback;
        }
      },
      set: function (key, val) {
        var k = PREFIX + String(key);
        var raw = JSON.stringify(val);
        if (bl && typeof bl.setStorageSync === "function") {
          try { bl.setStorageSync(k, raw); } catch (_e) {}
          return;
        }
        try {
          if (root.localStorage) root.localStorage.setItem(k, raw);
        } catch (_e) {}
      }
    };
  }

  function bindTouch(player) {
    if (!bl || typeof bl.onTouchStart !== "function") return;
    var lastX = 0, lastY = 0, lastPinch = 0, active = false;
    bl.onTouchStart(function (ev) {
      var touches = (ev && ev.touches) || [];
      if (touches.length === 1) {
        active = true;
        lastX = touches[0].clientX;
        lastY = touches[0].clientY;
      } else if (touches.length === 2) {
        active = false;
        lastPinch = Math.hypot(
          touches[0].clientX - touches[1].clientX,
          touches[0].clientY - touches[1].clientY
        );
      }
    });
    if (typeof bl.onTouchMove === "function") {
      bl.onTouchMove(function (ev) {
        var touches = (ev && ev.touches) || [];
        if (active && touches.length === 1) {
          var dx = touches[0].clientX - lastX;
          var dy = touches[0].clientY - lastY;
          lastX = touches[0].clientX;
          lastY = touches[0].clientY;
          player.orbit(dx, dy);
        } else if (touches.length === 2 && lastPinch > 0) {
          var d = Math.hypot(
            touches[0].clientX - touches[1].clientX,
            touches[0].clientY - touches[1].clientY
          );
          if (d > 4) {
            player.zoom(lastPinch / d);
            lastPinch = d;
          }
        }
      });
    }
    if (typeof bl.onTouchEnd === "function") {
      bl.onTouchEnd(function () { active = false; });
    }
  }

  root.SplaXBilibiliAdapter = {
    isBilibiliRuntime: Boolean(bl),
    createMainCanvas: createMainCanvas,
    getViewportSize: getViewportSize,
    createStorage: createStorage,
    bindTouch: bindTouch
  };
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
