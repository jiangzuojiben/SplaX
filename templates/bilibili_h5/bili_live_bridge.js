// Bilibili Live Open Platform & Interactive H5 Bridge (`bili_live_bridge.js`)
// Connects to a developer WebSocket relay forwarding Bilibili Live events
// (`LIVE_OPEN_PLATFORM_DM`, `LIVE_OPEN_PLATFORM_SEND_GIFT`, `LIVE_OPEN_PLATFORM_LIKE`)
// or runs a local simulator via `?demo=1` for zero-device testing.

(function (root) {
  "use strict";

  var listeners = [];
  function emitEvent(kind, payload) {
    root.__splaxLastLiveEvent = { kind: kind, payload: payload, ts: Date.now() };
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](kind, payload); } catch (_e) {}
    }
    if (root.__splaxLiteFallbackPlayer && typeof root.__splaxLiteFallbackPlayer.emitBus === "function") {
      root.__splaxLiteFallbackPlayer.emitBus("bili." + kind, payload);
      if (kind === "gift" || kind === "dm") {
        root.__splaxLiteFallbackPlayer.emitBus("score.add", { amount: kind === "gift" ? 50 : 10 });
      }
    }
  }

  function showDanmakuToast(text) {
    if (typeof document === "undefined") return;
    var hud = document.getElementById("bili-danmaku-feed");
    if (!hud) {
      hud = document.createElement("div");
      hud.id = "bili-danmaku-feed";
      hud.style.cssText =
        "position:fixed;top:calc(12px + env(safe-area-inset-top, 0px));right:12px;z-index:25;" +
        "display:flex;flex-direction:column;gap:6px;max-width:min(300px,78vw);pointer-events:none;";
      document.body.appendChild(hud);
    }
    var item = document.createElement("div");
    item.textContent = text;
    item.style.cssText =
      "padding:6px 10px;border-radius:8px;font-size:12px;color:#f0f6fc;" +
      "background:rgba(251,114,153,0.82);border:1px solid rgba(255,255,255,0.25);";
    hud.appendChild(item);
    while (hud.children.length > 4) hud.removeChild(hud.firstChild);
    setTimeout(function () {
      if (item.parentNode) item.parentNode.removeChild(item);
    }, 3500);
  }

  function handleWireMessage(raw) {
    try {
      var msg = typeof raw === "string" ? JSON.parse(raw) : raw;
      var cmd = String(msg.cmd || msg.type || "");
      var data = msg.data || msg;
      if (cmd === "LIVE_OPEN_PLATFORM_DM" || cmd === "dm") {
        showDanmakuToast((data.uname || "观众") + ": " + (data.msg || ""));
        emitEvent("dm", data);
      } else if (cmd === "LIVE_OPEN_PLATFORM_SEND_GIFT" || cmd === "gift") {
        showDanmakuToast((data.uname || "观众") + " 投喂了 " + (data.gift_name || "礼物"));
        emitEvent("gift", data);
      } else if (cmd === "LIVE_OPEN_PLATFORM_LIKE" || cmd === "like") {
        emitEvent("like", data);
      }
    } catch (_e) {}
  }

  function init() {
    if (typeof root.location === "undefined") return;
    var params = new URLSearchParams(root.location.search || "");
    var wsUrl = params.get("ws");
    var demo = params.get("demo") === "1";

    if (wsUrl && typeof root.WebSocket === "function") {
      try {
        var ws = new root.WebSocket(wsUrl);
        ws.onmessage = function (ev) { handleWireMessage(ev.data); };
        root.__splaxBiliWs = ws;
      } catch (_e) {}
    }

    if (demo) {
      var samples = [
        { cmd: "LIVE_OPEN_PLATFORM_DM", data: { uname: "UP主测试员", msg: "画面好丝滑！" } },
        { cmd: "LIVE_OPEN_PLATFORM_SEND_GIFT", data: { uname: "路过舰长", gift_name: "小花花", gift_num: 1 } }
      ];
      var idx = 0;
      setTimeout(function () { handleWireMessage(samples[idx++ % samples.length]); }, 800);
      setInterval(function () { handleWireMessage(samples[idx++ % samples.length]); }, 4500);
    }
  }

  root.SplaXBilibiliLive = {
    onEvent: function (fn) { listeners.push(fn); },
    simulate: handleWireMessage,
    init: init
  };

  init();
})(typeof globalThis !== "undefined" ? globalThis : window);
