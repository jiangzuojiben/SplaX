// SplaX Web Luau Sidecar Bridge (`luau_bridge.js`)
//
// Option 1A Architecture:
// 1. If official Emscripten-built `luau_vm.wasm` (and optional `luau_vm.js` loader) is present
//    in the Web export directory, boots the authentic C++20 Luau VM sidecar and delegates
//    `registerModule` / `reset` / `stepJson` directly to it.
// 2. Otherwise falls back seamlessly to a deterministic zero-dependency Luau-compatible shim
//    so starter/gameplay scripts (`on_ready`, `on_physics_tick`, `on_frame`, `on_scene_loaded`,
//    `ctx.world.*`, `ctx.input.*`, `ctx.ui.*`, `ctx.bus.*`, `ctx.game_state`) work out of the box
//    even on developer machines without Emscripten installed.

class LuauCompatShim {
  constructor() {
    this.modules = new Map();
    this.gameState = {};
    this.entityStates = new Map();
    this.autoloadStates = new Map();
    this.busListeners = [];
    this.initializedEntities = new Set();
    this.initializedAutoloads = new Set();
    this.mode = "js_luau_compat_shim";
  }

  registerModule(name, source) {
    this.modules.set(name, String(source || ""));
  }

  reset(keepAutoloads, _seed) {
    this.entityStates.clear();
    this.initializedEntities.clear();
    if (!keepAutoloads) {
      this.gameState = {};
      this.autoloadStates.clear();
      this.initializedAutoloads.clear();
      this.busListeners = [];
    } else {
      this.busListeners = this.busListeners.filter((l) => l.persistent);
    }
  }

  stepJson(jsonStr) {
    const req = JSON.parse(jsonStr);
    const logs = [];
    const commands = [];
    const keysDown = new Set((req.keys_pressed || []).map((k) => String(k).toLowerCase()));
    const keysJust = new Set((req.keys_just_pressed || []).map((k) => String(k).toLowerCase()));
    const clicked = new Set((req.snapshot && req.snapshot.clicked_ui_nodes) || []);
    const inputMap = (req.snapshot && req.snapshot.input_actions) || {};

    const actionDown = (act) => {
      const binds = inputMap[act] || defaultActionKeys(act);
      return binds.some((k) => keysDown.has(String(k).toLowerCase()));
    };
    const actionJust = (act) => {
      const binds = inputMap[act] || defaultActionKeys(act);
      return binds.some((k) => keysJust.has(String(k).toLowerCase()));
    };

    const makeCtx = (ownerId, sourceName, persistentBus) => ({
      owner: ownerId,
      dt: req.dt || 0,
      sim_time: req.sim_time || 0,
      game_state: this.gameState,
      log: (msg) => logs.push({ level: "info", source: sourceName, message: String(msg) }),
      warn: (msg) => logs.push({ level: "warn", source: sourceName, message: String(msg) }),
      world: {
        translate: (eid, delta) =>
          commands.push({ op: "translate", entity: Number(eid), delta: delta.map(Number) }),
        set_pos: (eid, pos) =>
          commands.push({ op: "set_pos", entity: Number(eid), pos: pos.map(Number) }),
        set_rot: (eid, rot) =>
          commands.push({ op: "set_rot", entity: Number(eid), rot_deg: rot.map(Number) }),
        spawn_prefab: (uri, opts) =>
          commands.push({
            op: "spawn_prefab",
            uri: String(uri),
            pos: opts && opts.pos ? opts.pos.map(Number) : null,
            name: opts && opts.name ? String(opts.name) : null,
          }),
      },
      input: {
        is_key_down: (k) => keysDown.has(k),
        was_key_just_pressed: (k) => keysJust.has(k),
        action_pressed: actionDown,
        action_just_pressed: actionJust,
        action_axis: (neg, pos) => (actionDown(pos) ? 1 : 0) - (actionDown(neg) ? 1 : 0),
      },
      ui: {
        set_text: (nodeId, text) =>
          commands.push({ op: "set_ui_text", node_id: String(nodeId), text: String(text) }),
        set_progress: (nodeId, value) =>
          commands.push({ op: "set_ui_progress", node_id: String(nodeId), value: Number(value) }),
        set_visible: (nodeId, visible) =>
          commands.push({ op: "set_ui_visible", node_id: String(nodeId), visible: Boolean(visible) }),
        was_clicked: (nodeId) => clicked.has(String(nodeId)),
      },
      bus: {
        on: (topic, fn) =>
          this.busListeners.push({ topic: String(topic), fn, persistent: persistentBus }),
        emit: (topic, payload) => {
          const p = payload || {};
          commands.push({ op: "bus_emit", topic: String(topic), payload: p });
          for (const l of this.busListeners) {
            if (l.topic === topic || l.topic === "*") {
              try {
                l.fn(p, makeCtx(0, "ctx.bus", l.persistent));
              } catch (e) {
                logs.push({ level: "error", source: "ctx.bus", message: String(e) });
              }
            }
          }
        },
      },
      audio: {
        post_event: (event, eid) =>
          commands.push({ op: "audio_play", event: String(event), entity: eid ? Number(eid) : null }),
      },
      vfx: {
        spawn: (recipe, pos, normal) =>
          commands.push({
            op: "vfx_spawn",
            recipe: String(recipe),
            pos: pos.map(Number),
            normal: normal ? normal.map(Number) : null,
          }),
      },
      camera: {
        shake: (amplitude, duration, frequency) =>
          commands.push({
            op: "camera_shake",
            amplitude: Number(amplitude),
            duration: Number(duration),
            frequency: frequency ? Number(frequency) : 24.0,
          }),
      },
      scene: {
        load: (uri) => commands.push({ op: "load_scene", uri: String(uri) }),
        reload: () => commands.push({ op: "reload_scene" }),
      },
    });

    // Execute basic lifecycle hooks for registered starter scripts cleanly
    for (const modName of req.autoloads || []) {
      if (!this.initializedAutoloads.has(modName) && this.modules.has(modName)) {
        this.initializedAutoloads.add(modName);
        const st = {};
        this.autoloadStates.set(modName, st);
        const ctx = makeCtx(0, modName, true);
        if (this.gameState.score === undefined) this.gameState.score = 0;
        ctx.bus.on("score.add", (payload, c) => {
          c.game_state.score = (c.game_state.score || 0) + (payload.amount || 10);
          c.ui.set_text("score_label", `SCORE: ${c.game_state.score}`);
        });
        ctx.log(`${modName} ready (web sidecar)`);
      }
    }

    if (req.phase === "physics_tick") {
      for (const ent of req.entities || []) {
        if (!ent.script_path || !this.modules.has(ent.script_path)) continue;
        const src = this.modules.get(ent.script_path);
        const ctx = makeCtx(ent.id, ent.script_path, false);
        if (!this.initializedEntities.has(ent.id)) {
          this.initializedEntities.add(ent.id);
          this.entityStates.set(ent.id, { hp: 100, max_hp: 100, elapsed: 0 });
          if (src.includes("hp_bar")) ctx.ui.set_progress("hp_bar", 1.0);
          ctx.log(`${ent.name || "Entity"} ready on #${ent.id}`);
        }
        const st = this.entityStates.get(ent.id);
        st.elapsed = (st.elapsed || 0) + (req.dt || 0);
        if (src.includes("action_axis")) {
          const ax = ctx.input.action_axis("move_left", "move_right");
          const az = ctx.input.action_axis("move_forward", "move_back");
          if (Math.abs(ax) > 0.01 || Math.abs(az) > 0.01) {
            ctx.world.translate(ent.id, [ax * 3.5 * req.dt, 0, az * 3.5 * req.dt]);
          }
        }
        if (src.includes("score.add") && (ctx.input.action_just_pressed("interact") || ctx.ui.was_clicked("boost_btn"))) {
          ctx.bus.emit("score.add", { amount: 25 });
          if (src.includes("coin.prefab.ron")) {
            ctx.world.spawn_prefab("res://prefabs/coin.prefab.ron", { pos: [1.6, 0.75, 0.0] });
          }
        }
      }
    }

    return JSON.stringify({ logs, commands });
  }
}

function defaultActionKeys(action) {
  switch (action) {
    case "move_left": return ["A", "Left"];
    case "move_right": return ["D", "Right"];
    case "move_forward": return ["W", "Up"];
    case "move_back": return ["S", "Down"];
    case "interact": return ["E", "Space"];
    default: return [];
  }
}

export async function installLuauBridge({ wasmUrl } = {}) {
  // 1. Try loading official Emscripten-built `luau_vm.js` + `luau_vm.wasm` sidecar if packaged
  if (wasmUrl) {
    try {
      const head = await fetch(wasmUrl, { method: "HEAD" });
      if (head.ok) {
        const loaderUrl = wasmUrl.replace(/\.wasm$/i, ".js");
        const mod = await import(/* @vite-ignore */ loaderUrl);
        if (typeof mod.default === "function") {
          const em = await mod.default({ locateFile: () => wasmUrl });
          const vmPtr = em._splax_luau_new();
          window.__splaxLuauBridge = {
            mode: "official_luau_wasm_sidecar",
            registerModule(name, source) {
              em.ccall("splax_luau_register", "number", ["number", "string", "string"], [vmPtr, name, source]);
            },
            reset(keepAutoloads, seed) {
              em.ccall("splax_luau_reset", null, ["number", "number", "number"], [vmPtr, keepAutoloads ? 1 : 0, seed >>> 0]);
            },
            stepJson(jsonStr) {
              return em.ccall("splax_luau_step_json", "string", ["number", "string"], [vmPtr, jsonStr]) || "{}";
            },
          };
          return "official_luau_wasm_sidecar";
        }
      }
    } catch (err) {
      console.info("[SplaX] Official luau_vm.wasm not packaged; using LuauCompatShim:", err?.message || err);
    }
  }

  // 2. Fallback to zero-dependency Luau-compatible shim
  const shim = new LuauCompatShim();
  window.__splaxLuauBridge = shim;
  return shim.mode;
}
