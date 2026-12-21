// SplaX Web Luau Sidecar Bridge (`luau_bridge.js`)
//
// Option 1A Architecture:
// 1. If official Emscripten-built `luau_vm.wasm` (+ `luau_vm.js`) is present in the Web export directory,
//    boots the authentic C++20 Luau VM sidecar (`official_luau_wasm_sidecar`) and delegates directly to it.
// 2. Otherwise boots `LuauWebRuntime` (`web_luau_transpiler_vm`), a self-contained tokenizer + recursive-descent
//    Luau-to-JS compiler + 1-based Luau table & stdlib VM that executes real project `.luau` modules
//    (`on_ready`, `on_physics_tick`, `on_frame`, `on_scene_loaded`, `bus_event`, `require`, `self` state,
//    `local`, `if/elseif/else`, `for`/`while`/`repeat`, `math.*`, `string.*`, `table.*`, `pairs`/`ipairs`,
//    typed annotations) deterministically in any WebGPU browser with zero external toolchain dependencies.

const __MRET = Symbol("luau_mret");
const __HOOK_GEN = Symbol("luau_hook_gen");
const __VAL_GEN = Symbol("luau_val_gen");
const __TEMP_PAID = Symbol("luau_temp_paid");
const __TEMP_PAID_GEN = Symbol("luau_temp_paid_gen");
const __WRITTEN_KEYS = Symbol("luau_written_keys");
const __WRITTEN_KEYS_GEN = Symbol("luau_written_keys_gen");
const __PERSIST_REFS = Symbol("luau_persist_refs");
const __UPVAL_CELL = Symbol("luau_upval_cell");
const __SPLAX_ENV = Symbol("luau_closure_env");
let __activeHookGen = 0;
function __cell(v) {
  return __activeHookGen
    ? { [__UPVAL_CELL]: true, [__HOOK_GEN]: __activeHookGen, [__VAL_GEN]: __activeHookGen, v }
    : { [__UPVAL_CELL]: true, v };
}
function __bindEnv(fn, cells) {
  if (typeof fn === "function" && Array.isArray(cells) && cells.length > 0) {
    fn[__SPLAX_ENV] = cells;
  }
  return fn;
}
function __canonicalArrayIndex(k, maxN) {
  if (typeof k !== "string" || k.length === 0) return -1;
  const idx = Number(k);
  return Number.isSafeInteger(idx) && idx >= 1 && idx <= maxN && String(idx) === k ? idx : -1;
}
function __isHeapVal(v) {
  return (typeof v === "object" && v !== null) || typeof v === "function" || typeof v === "string";
}
function __mret(...vals) {
  return { [__MRET]: vals };
}
function __first(v) {
  return v && typeof v === "object" && __MRET in v ? v[__MRET][0] : v;
}
function __unpackMret(v) {
  return v && typeof v === "object" && __MRET in v ? v[__MRET] : [v];
}
function __truthy(v) {
  return v !== false && v !== null && v !== undefined;
}
function __len(v) {
  if (typeof v === "string") return v.length;
  if (Array.isArray(v)) return v.length;
  if (v && typeof v === "object") {
    let n = 0;
    while (v[n + 1] !== undefined && v[n + 1] !== null) n++;
    return n;
  }
  return 0;
}
function __tbl(arr, kv, allocFn, hookGen = __activeHookGen) {
  const o = {};
  if (hookGen) o[__HOOK_GEN] = hookGen;
  let count = 1;
  if (arr) {
    count += arr.length;
    for (let i = 0; i < arr.length; i++) {
      o[i + 1] = arr[i];
    }
  }
  if (kv) {
    count += kv.length;
    for (const [k, v] of kv) {
      o[k] = v;
    }
  }
  if (allocFn) {
    const paid = count * 64;
    allocFn(paid);
    if (hookGen) {
      o[__TEMP_PAID_GEN] = hookGen;
      o[__TEMP_PAID] = paid;
    }
  }
  return o;
}
function __toSeqArray(val) {
  if (val === undefined || val === null) return [];
  if (Array.isArray(val)) return val.slice();
  if (typeof val === "object") {
    const out = [];
    const n = __len(val);
    for (let i = 1; i <= n; i++) out.push(val[i]);
    return out;
  }
  return [];
}
function __normalizeLuaDto(val, depth = 0) {
  if (depth > 12 || val === undefined || val === null) return val;
  if (typeof val !== "object") return val;
  if (Array.isArray(val)) return val.map((v) => __normalizeLuaDto(v, depth + 1));
  const keys = Object.keys(val);
  if (keys.length > 0 && keys.every((k) => /^\d+$/.test(k))) {
    const n = __len(val);
    if (n === keys.length) {
      const arr = [];
      for (let i = 1; i <= n; i++) arr.push(__normalizeLuaDto(val[i], depth + 1));
      return arr;
    }
  }
  const obj = {};
  for (const [k, v] of Object.entries(val)) {
    if (v !== undefined) obj[k] = __normalizeLuaDto(v, depth + 1);
  }
  return obj;
}
function __normalizeRuleDto(r) {
  if (!r || typeof r !== "object") return r;
  const norm = __normalizeLuaDto(r);
  norm.required_tags = __toSeqArray(r.required_tags).map(String);
  if (r.tags !== undefined && r.tags !== null) {
    norm.tags = __toSeqArray(r.tags).map(String);
  }
  if (r.rumble !== undefined && r.rumble !== null) {
    const rb = __toSeqArray(r.rumble).map(Number);
    if (rb.length >= 3 && rb.every(Number.isFinite)) norm.rumble = [rb[0], rb[1], rb[2]];
  }
  return norm;
}
function __normalizeMatrixAssetDto(a) {
  if (!a || typeof a !== "object") return a;
  const norm = __normalizeLuaDto(a);
  norm.rules = __toSeqArray(a.rules).map(__normalizeRuleDto);
  return norm;
}
function __isReservedContactLayer(layer) {
  const s = String(layer || "").trim().toLowerCase();
  return s === "engine_default" || s === "project" || s === "scene";
}
function __toVec3(v, fallback = [0, 0, 0]) {
  if (!v || typeof v !== "object") return fallback;
  if (Array.isArray(v)) return [Number(v[0] ?? 0), Number(v[1] ?? 0), Number(v[2] ?? 0)];
  return [
    Number(v[1] ?? v.x ?? fallback[0]),
    Number(v[2] ?? v.y ?? fallback[1]),
    Number(v[3] ?? v.z ?? fallback[2]),
  ];
}
function __vecToLua(arr) {
  return __tbl([Number(arr[0] ?? 0), Number(arr[1] ?? 0), Number(arr[2] ?? 0)]);
}

function __makeStdlib(logs, sourceName, moduleLoader, allocFn, hooks) {
  const mathLib = {
    abs: Math.abs,
    acos: Math.acos,
    asin: Math.asin,
    atan: Math.atan,
    atan2: Math.atan2,
    ceil: Math.ceil,
    cos: Math.cos,
    deg: (r) => (r * 180) / Math.PI,
    exp: Math.exp,
    floor: Math.floor,
    fmod: (a, b) => a % b,
    huge: Infinity,
    log: (x, base) => (base === undefined ? Math.log(x) : Math.log(x) / Math.log(base)),
    log10: Math.log10,
    max: Math.max,
    min: Math.min,
    modf: (x) => {
      const i = x < 0 ? Math.ceil(x) : Math.floor(x);
      return __mret(i, x - i);
    },
    pi: Math.PI,
    pow: Math.pow,
    rad: (d) => (d * Math.PI) / 180,
    random: (a, b) => {
      if (a === undefined) return Math.random();
      if (b === undefined) return Math.floor(Math.random() * a) + 1;
      return Math.floor(Math.random() * (b - a + 1)) + a;
    },
    round: Math.round,
    sign: Math.sign,
    sin: Math.sin,
    sqrt: Math.sqrt,
    tan: Math.tan,
    clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
    lerp: (a, b, t) => a + (b - a) * t,
  };
  const tableLib = {
    insert: (t, posOrVal, valOpt) => {
      const n = __len(t);
      const inserted = valOpt === undefined ? posOrVal : valOpt;
      const pos = valOpt === undefined ? n + 1 : Math.max(1, Math.min(n + 1, Number(posOrVal)));
      if (hooks?.onInsert) {
        hooks.onInsert(t, inserted, pos, n);
      } else if (allocFn) {
        allocFn(64);
      }
      if (valOpt === undefined) {
        t[n + 1] = posOrVal;
      } else {
        for (let i = n; i >= pos; i--) t[i + 1] = t[i];
        t[pos] = valOpt;
      }
    },
    remove: (t, posOpt) => {
      const n = __len(t);
      if (n === 0) return undefined;
      const pos = posOpt === undefined ? n : Number(posOpt);
      if (pos < 1 || pos > n) return undefined;
      const removed = t[pos];
      for (let i = pos; i < n; i++) t[i] = t[i + 1];
      delete t[n];
      if (hooks?.onRemove) hooks.onRemove(t, removed, pos, n);
      return removed;
    },
    concat: (t, sep = "", i = 1, j = __len(t)) => {
      const parts = [];
      for (let k = i; k <= j; k++) parts.push(String(t[k] ?? ""));
      const res = parts.join(sep);
      if (hooks?.onAllocString) return hooks.onAllocString(res);
      if (allocFn) allocFn(res.length * 2 + 16);
      return res;
    },
    sort: (t, cmp) => {
      const n = __len(t);
      if (n <= 1) return;
      const arr = [];
      for (let i = 1; i <= n; i++) arr.push({ v: t[i], origIdx: i });
      arr.sort(
        cmp
          ? (a, b) => (__truthy(cmp(a.v, b.v)) ? -1 : __truthy(cmp(b.v, a.v)) ? 1 : 0)
          : (a, b) => (a.v < b.v ? -1 : a.v > b.v ? 1 : 0),
      );
      for (let i = 0; i < n; i++) t[i + 1] = arr[i].v;
      if (hooks?.onSort) hooks.onSort(t, arr, n);
    },
    clone: (t) => {
      if (t && typeof t === "object") {
        const keys = Object.keys(t);
        const paid = (keys.length + 1) * 64;
        if (allocFn) allocFn(paid);
        // R11-02: Copy ONLY script-visible enumerable string keys — never copy internal Symbol
        // metadata (`__PERSIST_REFS`, `__WRITTEN_KEYS`, `__TEMP_PAID`, etc.) via `{ ...t }`!
        const copy = {};
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          copy[k] = t[k];
        }
        if (__activeHookGen) {
          copy[__HOOK_GEN] = __activeHookGen;
          if (allocFn) {
            copy[__TEMP_PAID_GEN] = __activeHookGen;
            copy[__TEMP_PAID] = paid;
          }
        }
        return copy;
      }
      return t;
    },
    find: (t, needle, init = 1) => {
      const n = __len(t);
      for (let i = init; i <= n; i++) if (t[i] === needle) return i;
      return undefined;
    },
    clear: (t) => {
      if (t && typeof t === "object") {
        const keys = Object.keys(t);
        if (keys.length > 0) {
          const vals = keys.map((k) => t[k]);
          for (const k of keys) delete t[k];
          if (hooks?.onClear) hooks.onClear(t, keys.length, vals);
        }
      }
    },
  };
  const stringLib = {
    len: (s) => String(s).length,
    lower: (s) => String(s).toLowerCase(),
    upper: (s) => String(s).toUpperCase(),
    sub: (s, i, j) => {
      const str = String(s);
      const len = str.length;
      let start = i < 0 ? Math.max(0, len + i) : Math.max(0, i - 1);
      let end = j === undefined ? len : j < 0 ? len + j + 1 : Math.min(len, j);
      return start >= end ? "" : str.slice(start, end);
    },
    format: (fmt, ...args) => {
      let idx = 0;
      return String(fmt).replace(/%([+-]?\d*(?:\.\d+)?[dfsxX%])/g, (m, spec) => {
        if (spec === "%") return "%";
        const arg = args[idx++];
        if (spec.endsWith("d")) return String(Math.trunc(Number(arg ?? 0)));
        if (spec.endsWith("f")) {
          const p = spec.match(/\.(\d+)f/);
          return Number(arg ?? 0).toFixed(p ? Number(p[1]) : 6);
        }
        if (spec.endsWith("x")) return Math.trunc(Number(arg ?? 0)).toString(16);
        if (spec.endsWith("X")) return Math.trunc(Number(arg ?? 0)).toString(16).toUpperCase();
        return String(arg ?? "");
      });
    },
    find: (s, pat, init = 1) => {
      const idx = String(s).indexOf(String(pat), Math.max(0, init - 1));
      return idx < 0 ? undefined : __mret(idx + 1, idx + String(pat).length);
    },
    split: (s, sep = "") => {
      const parts = String(s).split(String(sep));
      return __tbl(parts, null, allocFn);
    },
    rep: (s, n) => {
      const count = Math.max(0, n | 0);
      const str = String(s);
      const res = str.repeat(count);
      if (hooks?.onAllocString) return hooks.onAllocString(res);
      if (allocFn) allocFn(res.length * 2 + 16);
      return res;
    },
  };
  return {
    math: mathLib,
    table: tableLib,
    string: stringLib,
    tostring: (v) => (v === undefined || v === null ? "nil" : String(v)),
    tonumber: (v) => {
      const n = Number(v);
      return Number.isFinite(n) ? n : undefined;
    },
    type: (v) => {
      if (v === undefined || v === null) return "nil";
      if (typeof v === "boolean") return "boolean";
      if (typeof v === "number") return "number";
      if (typeof v === "string") return "string";
      if (typeof v === "function") return "function";
      return "table";
    },
    pairs: (t) => {
      if (!t || typeof t !== "object") return [];
      return Object.entries(t).map(([k, v]) => [isNaN(Number(k)) ? k : Number(k), v]);
    },
    ipairs: (t) => {
      if (!t || typeof t !== "object") return [];
      const out = [];
      for (let i = 1; t[i] !== undefined && t[i] !== null; i++) out.push([i, t[i]]);
      return out;
    },
    unpack: (t, i = 1, j = __len(t)) => {
      const vals = [];
      for (let k = i; k <= j; k++) vals.push(t[k]);
      return __mret(...vals);
    },
    select: (index, ...args) => (index === "#" ? args.length : __mret(...args.slice(Number(index) - 1))),
    print: (...args) => logs.push({ level: "info", source: sourceName(), message: args.map(String).join("\t") }),
    warn: (...args) => logs.push({ level: "warn", source: sourceName(), message: args.map(String).join("\t") }),
    error: (msg) => {
      throw new Error(String(msg));
    },
    pcall: (fn, ...args) => {
      try {
        const res = fn(...args);
        return __mret(true, ...__unpackMret(res));
      } catch (e) {
        return __mret(false, String(e?.message || e));
      }
    },
    setmetatable: (t) => t,
    getmetatable: () => undefined,
    require: (name) => moduleLoader(String(name)),
    Vector3: { new: (x = 0, y = 0, z = 0) => __tbl([x, y, z], null, allocFn) },
  };
}

// ── Compact Luau Tokenizer & Recursive-Descent Transpiler to JS ──
const LUAU_KEYWORDS = new Set([
  "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
  "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true",
  "until", "while", "continue",
]);
const JS_RESERVED_WORDS = new Set([
  "null", "undefined", "try", "catch", "finally", "throw", "class", "extends", "super", "this",
  "new", "delete", "void", "typeof", "instanceof", "switch", "case", "default",
  "const", "let", "var", "with", "debugger", "export", "import", "yield",
  "await", "enum", "implements", "interface", "package", "private", "protected",
  "public", "static", "eval", "arguments", "async", "of",
]);

function tokenizeLuau(src) {
  const toks = [];
  let i = 0;
  const n = src.length;
  const readLongBracket = (start) => {
    if (src[start] !== "[") return null;
    let eq = 0;
    let p = start + 1;
    while (p < n && src[p] === "=") {
      eq++;
      p++;
    }
    if (src[p] !== "[") return null;
    p++;
    if (src[p] === "\r") p++;
    if (src[p] === "\n") p++;
    const close = "]" + "=".repeat(eq) + "]";
    const endIdx = src.indexOf(close, p);
    if (endIdx < 0) return { text: src.slice(p), next: n };
    return { text: src.slice(p, endIdx), next: endIdx + close.length };
  };

  while (i < n) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if (ch === "-" && src[i + 1] === "-") {
      i += 2;
      const lb = readLongBracket(i);
      if (lb) {
        i = lb.next;
      } else {
        while (i < n && src[i] !== "\n") i++;
      }
      continue;
    }
    if (ch === "[") {
      const lb = readLongBracket(i);
      if (lb) {
        toks.push({ t: "str", v: lb.text });
        i = lb.next;
        continue;
      }
    }
    if (ch === '"' || ch === "'") {
      const q = ch;
      i++;
      let out = "";
      while (i < n && src[i] !== q) {
        if (src[i] === "\\" && i + 1 < n) {
          i++;
          const esc = src[i++];
          out += esc === "n" ? "\n" : esc === "r" ? "\r" : esc === "t" ? "\t" : esc;
        } else {
          out += src[i++];
        }
      }
      if (i < n) i++;
      toks.push({ t: "str", v: out });
      continue;
    }
    if (ch === "`") {
      i++;
      let out = "";
      while (i < n && src[i] !== "`") out += src[i++];
      if (i < n) i++;
      toks.push({ t: "str", v: out });
      continue;
    }
    if (/[0-9]/.test(ch) || (ch === "." && /[0-9]/.test(src[i + 1] || ""))) {
      let start = i;
      if (ch === "0" && (src[i + 1] === "x" || src[i + 1] === "X")) {
        i += 2;
        while (i < n && /[0-9a-fA-F_]/.test(src[i])) i++;
      } else if (ch === "0" && (src[i + 1] === "b" || src[i + 1] === "B")) {
        i += 2;
        while (i < n && /[01_]/.test(src[i])) i++;
      } else {
        while (i < n && /[0-9_]/.test(src[i])) i++;
        if (src[i] === "." && src[i + 1] !== ".") {
          i++;
          while (i < n && /[0-9_]/.test(src[i])) i++;
        }
        if (src[i] === "e" || src[i] === "E") {
          i++;
          if (src[i] === "+" || src[i] === "-") i++;
          while (i < n && /[0-9_]/.test(src[i])) i++;
        }
      }
      toks.push({ t: "num", v: Number(src.slice(start, i).replace(/_/g, "")) });
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let start = i;
      while (i < n && /[A-Za-z0-9_]/.test(src[i])) i++;
      const word = src.slice(start, i);
      toks.push({ t: LUAU_KEYWORDS.has(word) ? "kw" : "id", v: word });
      continue;
    }
    const two = src.slice(i, i + 2);
    const three = src.slice(i, i + 3);
    if (three === "...") {
      toks.push({ t: "op", v: "..." });
      i += 3;
    } else if (["==", "~=", "<=", ">=", "..", "//", "::", "->", "+=", "-=", "*=", "/="].includes(two)) {
      toks.push({ t: "op", v: two });
      i += 2;
    } else {
      toks.push({ t: "op", v: ch });
      i++;
    }
  }
  toks.push({ t: "eof", v: "" });
  return toks;
}

export function compileLuauToJs(source, chunkName = "chunk") {
  const toks = tokenizeLuau(source);
  let pos = 0;
  let tmpId = 0;
  // R7-04: Prefix all compiler-generated JS identifiers with `$` (illegal in Luau, legal in JS)
  // so generated temp/shadow names can NEVER collide with ANY valid Luau user identifier!
  const fresh = (p = "_t") => `$${p}_${tmpId++}`;
  const cur = () => toks[pos] || { t: "eof", v: "" };
  const is = (t, v) => cur().t === t && (v === undefined || cur().v === v);
  const eat = (t, v) => {
    if (is(t, v)) return toks[pos++];
    return null;
  };
  const expect = (t, v) => {
    const tok = eat(t, v);
    if (!tok) throw new SyntaxError(`[Luau:${chunkName}] expected '${v || t}', got '${cur().v}'`);
    return tok;
  };

  // Skip optional Luau type annotation after `:`
  function skipTypeAnnotation(allowRetArrow = true) {
    let depthParen = 0;
    let depthBrace = 0;
    let depthAngle = 0;
    while (!is("eof")) {
      const tok = cur();
      if (depthParen === 0 && depthBrace === 0 && depthAngle === 0) {
        if (tok.t === "op" && [",", "=", ")", "}", "]"].includes(tok.v)) break;
        if (tok.t === "kw" && ["then", "do", "in", "else", "elseif", "end", "until", "return", "local", "if", "for", "while", "repeat", "function", "break"].includes(tok.v)) break;
        if (!allowRetArrow && tok.t === "op" && tok.v === "->") break;
      }
      if (tok.v === "(") depthParen++;
      else if (tok.v === ")" && depthParen > 0) depthParen--;
      else if (tok.v === ")" && depthParen === 0) break;
      else if (tok.v === "{") depthBrace++;
      else if (tok.v === "}" && depthBrace > 0) depthBrace--;
      else if (tok.v === "}" && depthBrace === 0) break;
      else if (tok.v === "<") depthAngle++;
      else if (tok.v === ">" && depthAngle > 0) depthAngle--;
      pos++;
    }
  }

  function skipTypeStatement() {
    while (!is("eof") && !is("op", "=")) pos++;
    if (eat("op", "=")) {
      // Skip RHS type expression up to statement boundary
      let depth = 0;
      while (!is("eof")) {
        const tok = cur();
        if (tok.v === "(" || tok.v === "{" || tok.v === "<") depth++;
        else if (tok.v === ")" || tok.v === "}" || tok.v === ">") depth = Math.max(0, depth - 1);
        else if (depth === 0) {
          if (tok.t === "kw" || (tok.t === "id" && toks[pos + 1]?.v === "type") || (tok.t === "id" && toks[pos + 1]?.v === "=")) {
            if (!["nil", "true", "false"].includes(tok.v)) break;
          }
          if (tok.v === ";") {
            pos++;
            break;
          }
        }
        pos++;
      }
    }
  }

  // Structured chunk builders + true lexical scope stack & free-variable capture analysis
  // (eliminates string-regex corruption R5-06, tracks generic-for captures R5-01, avoids
  // retaining uncaptured factory temporaries R5-03, and respects block shadowing R5-04!).
  function c(strings, ...vals) {
    const out = [];
    for (let i = 0; i < strings.length; i++) {
      if (strings[i]) out.push(strings[i]);
      if (i < vals.length) out.push(vals[i]);
    }
    return out;
  }
  function cJoin(arr, sep) {
    const out = [];
    for (let i = 0; i < arr.length; i++) {
      if (i > 0 && sep) out.push(sep);
      out.push(arr[i]);
    }
    return out;
  }
  function flattenChunks(x) {
    if (typeof x === "function") return flattenChunks(x());
    if (Array.isArray(x)) {
      let s = "";
      for (let i = 0; i < x.length; i++) s += flattenChunks(x[i]);
      return s;
    }
    return x === null || x === undefined ? "" : String(x);
  }

  let nextFnId = 1;
  const scopeStack = [
    {
      isFn: false,
      isModuleRoot: true,
      ownerFnId: 0,
      freeBindings: null,
      vars: new Map(),
    },
  ];
  const loopStack = [];
  function curScope() {
    return scopeStack[scopeStack.length - 1];
  }
  function curFnScope() {
    for (let i = scopeStack.length - 1; i >= 0; i--) {
      if (scopeStack[i].isFn) return scopeStack[i];
    }
    return null;
  }
  function curFnId() {
    return curScope().ownerFnId;
  }
  function pushBlockScope() {
    const top = curScope();
    scopeStack.push({
      isFn: false,
      isModuleRoot: false,
      ownerFnId: top.ownerFnId,
      freeBindings: null,
      vars: new Map(),
    });
  }
  function pushFnScope() {
    const fnScope = {
      isFn: true,
      isModuleRoot: false,
      ownerFnId: nextFnId++,
      freeBindings: new Set(),
      vars: new Map(),
    };
    scopeStack.push(fnScope);
    return fnScope;
  }
  function popScope() {
    return scopeStack.pop();
  }
  function hasVisibleBinding(name) {
    for (let i = scopeStack.length - 1; i >= 0; i--) {
      if (scopeStack[i].vars.has(name)) return true;
    }
    return false;
  }
  function declareVar(name) {
    const sc = curScope();
    // R6-06 + R10: Assign a unique `$`-prefixed JS identifier whenever a binding shadows an
    // outer/earlier binding OR uses a JS reserved word (e.g. `local function try()`)!
    const jsName = hasVisibleBinding(name) || JS_RESERVED_WORDS.has(name) ? fresh(`_${name}`) : name;
    const binding = {
      name,
      jsName,
      ownerFnId: sc.ownerFnId,
      isModuleTop: sc.isModuleRoot,
      captured: false,
    };
    sc.vars.set(name, binding);
    return binding;
  }
  function resolveVar(name, markCapture) {
    const activeFn = curFnId();
    for (let i = scopeStack.length - 1; i >= 0; i--) {
      const sc = scopeStack[i];
      if (sc.vars.has(name)) {
        const b = sc.vars.get(name);
        // R6-01 + R6-04 + R8-01: Mark captured non-module-top bindings so they use ONE shared
        // upvalue cell (`__cell`) across all closures that capture them — conserving exact
        // refcounts on rebinding (`history = newTbl`) without merging dead sibling captures!
        if (markCapture && b.ownerFnId !== activeFn && !b.isModuleTop) {
          b.captured = true;
          for (let j = scopeStack.length - 1; j > i; j--) {
            if (scopeStack[j].isFn) scopeStack[j].freeBindings.add(b);
          }
        }
        return b;
      }
    }
    return null;
  }
  function readBindingChunk(name, binding) {
    if (!binding) return name;
    return () => (binding.captured ? `${binding.jsName}.v` : binding.jsName);
  }
  function declBindingChunk(binding, valChunk) {
    return () =>
      binding.captured
        ? c`let ${binding.jsName} = __cell(${valChunk});`
        : c`let ${binding.jsName} = ${valChunk};`;
  }
  function envRegChunk(binding) {
    if (binding.isModuleTop) {
      return ` __regRoot(() => ${binding.jsName});`;
    }
    return "";
  }

  function parseBlock(stopWords) {
    const out = [];
    while (!is("eof")) {
      while (eat("op", ";")) {}
      if (is("eof") || (cur().t === "kw" && stopWords.includes(cur().v))) break;
      out.push(parseStmt());
    }
    return cJoin(out, "\n");
  }

  function parseParams() {
    expect("op", "(");
    const params = [];
    while (!is("op", ")") && !is("eof")) {
      if (eat("op", "...")) {
        params.push("...__varargs");
        if (eat("op", ":")) skipTypeAnnotation();
        break;
      }
      const id = expect("id").v;
      if (eat("op", ":")) skipTypeAnnotation();
      params.push(id);
      if (!eat("op", ",")) break;
    }
    expect("op", ")");
    if (eat("op", ":")) skipTypeAnnotation(true);
    return params;
  }

  function parseFuncBody(prependSelf = false) {
    const params = parseParams();
    if (prependSelf && params[0] !== "self") params.unshift("self");
    const fnScope = pushFnScope();
    const jsParams = [];
    const paramBindings = [];
    for (const p of params) {
      if (p.startsWith("...")) {
        jsParams.push(p);
      } else {
        const b = declareVar(p);
        jsParams.push(b.jsName);
        paramBindings.push(b);
      }
    }
    const body = parseBlock(["end"]);
    popScope();
    expect("kw", "end");
    const boxParamsChunk = () => {
      let s = "";
      for (let i = 0; i < paramBindings.length; i++) {
        const b = paramBindings[i];
        if (b.captured) s += `${b.jsName} = __cell(${b.jsName});\n`;
      }
      return s;
    };
    const fnChunk = c`function(${jsParams.join(", ")}) {\n__enter(); try {\n${boxParamsChunk}${body}\n} finally { __exit(); }\n}`;
    return () => {
      if (fnScope.freeBindings.size === 0) return fnChunk;
      const cells = Array.from(fnScope.freeBindings)
        .map((b) => b.jsName)
        .join(", ");
      return c`__bindEnv(${fnChunk}, [${cells}])`;
    };
  }

  function emitIdentAssign(name, binding, valChunk) {
    const activeFn = curFnId();
    return () => {
      if (binding && binding.captured) {
        return c`__setCell(${binding.jsName}, ${valChunk});`;
      }
      const jsId = binding ? binding.jsName : name;
      if (activeFn > 0 && (!binding || binding.ownerFnId !== activeFn)) {
        const oVar = fresh("_o");
        const nVar = fresh("_n");
        return c`{ const ${oVar} = typeof ${jsId} === "undefined" ? undefined : ${jsId}; const ${nVar} = ${valChunk}; __rebind(${oVar}, ${nVar}); ${jsId} = ${nVar}; }`;
      }
      return c`${jsId} = ${valChunk};`;
    };
  }

  function emitLhsAssign(lhs, valChunk) {
    if (lhs.kind === "prop") {
      return c`__set(${lhs.obj}, ${JSON.stringify(lhs.prop)}, ${valChunk});`;
    }
    if (lhs.kind === "index") {
      return c`__set(${lhs.obj}, ${lhs.key}, ${valChunk});`;
    }
    if (lhs.kind === "ident") {
      return emitIdentAssign(lhs.name, lhs.binding, valChunk);
    }
    return c`${lhs.chunk} = ${valChunk};`;
  }

  function parseStmt() {
    if ((is("id", "export") && toks[pos + 1]?.v === "type") || (is("id", "type") && toks[pos + 1]?.t === "id")) {
      if (is("id", "export")) pos++;
      pos++;
      skipTypeStatement();
      return "";
    }
    if (eat("kw", "local")) {
      if (eat("kw", "function")) {
        const name = expect("id").v;
        const b = declareVar(name);
        const fnChunk = parseFuncBody(false);
        return () =>
          b.captured
            ? c`let ${b.jsName} = __cell(undefined); __setCell(${b.jsName}, ${fnChunk});${envRegChunk(b)}`
            : c`let ${b.jsName} = ${fnChunk};${envRegChunk(b)}`;
      }
      const names = [];
      do {
        names.push(expect("id").v);
        if (eat("op", ":")) skipTypeAnnotation();
      } while (eat("op", ","));
      let exprs = null;
      if (eat("op", "=")) {
        // Parse RHS BEFORE declaring LHS names in current scope (matches Lua semantics `local x = x`)
        exprs = parseExprList();
      }
      const bindings = names.map((n) => declareVar(n));
      const regChunks = bindings.map((b) => envRegChunk(b));
      if (exprs) {
        if (bindings.length === 1 && exprs.length === 1) {
          return c`${declBindingChunk(bindings[0], c`__first(${exprs[0]})`)}${regChunks}`;
        }
        return c`${compileMultiAssign(bindings, exprs, true)}${regChunks}`;
      }
      return c`${cJoin(bindings.map((b) => declBindingChunk(b, "undefined")), " ")}${regChunks}`;
    }
    if (eat("kw", "function")) {
      const head = expect("id").v;
      const headBinding = resolveVar(head, true);
      const headChunk = readBindingChunk(head, headBinding);
      let lhs = { kind: "ident", name: head, binding: headBinding, chunk: headChunk };
      let isMethod = false;
      while (eat("op", ".")) {
        const prop = expect("id").v;
        lhs = { kind: "prop", obj: lhs.chunk, prop, chunk: c`${lhs.chunk}.${prop}` };
      }
      if (eat("op", ":")) {
        const prop = expect("id").v;
        lhs = { kind: "prop", obj: lhs.chunk, prop, chunk: c`${lhs.chunk}.${prop}` };
        isMethod = true;
      }
      return emitLhsAssign(lhs, parseFuncBody(isMethod));
    }
    if (eat("kw", "if")) {
      const parts = [c`if (__truthy(${parseExpr()})) {\n`];
      expect("kw", "then");
      pushBlockScope();
      parts.push(parseBlock(["elseif", "else", "end"]), "\n}");
      popScope();
      while (eat("kw", "elseif")) {
        parts.push(c` else if (__truthy(${parseExpr()})) {\n`);
        expect("kw", "then");
        pushBlockScope();
        parts.push(parseBlock(["elseif", "else", "end"]), "\n}");
        popScope();
      }
      if (eat("kw", "else")) {
        pushBlockScope();
        parts.push(c` else {\n${parseBlock(["end"])}\n}`);
        popScope();
      }
      expect("kw", "end");
      return parts;
    }
    if (eat("kw", "while")) {
      const cond = parseExpr();
      expect("kw", "do");
      loopStack.push({ isRepeat: false, condChunk: null });
      pushBlockScope();
      const body = parseBlock(["end"]);
      popScope();
      loopStack.pop();
      expect("kw", "end");
      return c`while (__truthy(${cond})) {\n__tick();\n${body}\n}`;
    }
    if (eat("kw", "repeat")) {
      // R6-06: Evaluate `until cond` INSIDE the repeat block scope so `repeat local done = true until done`
      // sees locals declared inside the loop body, and `continue` evaluates `cond` before looping!
      const loopInfo = { isRepeat: true, condChunk: null };
      loopStack.push(loopInfo);
      pushBlockScope();
      const body = parseBlock(["until"]);
      expect("kw", "until");
      const cond = parseExpr();
      loopInfo.condChunk = cond;
      popScope();
      loopStack.pop();
      return c`for (;;) {\n__tick();\n${body}\nif (__truthy(${cond})) break;\n}`;
    }
    if (eat("kw", "do")) {
      pushBlockScope();
      const body = parseBlock(["end"]);
      popScope();
      expect("kw", "end");
      return c`{\n${body}\n}`;
    }
    if (eat("kw", "for")) {
      const firstVar = expect("id").v;
      if (eat("op", ":")) skipTypeAnnotation();
      if (eat("op", "=")) {
        const start = parseExpr();
        expect("op", ",");
        const limit = parseExpr();
        const step = eat("op", ",") ? parseExpr() : "1";
        expect("kw", "do");
        loopStack.push({ isRepeat: false, condChunk: null });
        pushBlockScope();
        const bFirst = declareVar(firstVar);
        const body = parseBlock(["end"]);
        popScope();
        loopStack.pop();
        expect("kw", "end");
        const sVar = fresh("_step");
        const lVar = fresh("_lim");
        const iVar = fresh("_idx");
        return () =>
          bFirst.captured
            ? c`{ let ${sVar} = ${step}; let ${lVar} = ${limit}; for (let ${iVar} = ${start}; ${sVar} >= 0 ? ${iVar} <= ${lVar} : ${iVar} >= ${lVar}; ${iVar} += ${sVar}) {\n__tick();\nlet ${bFirst.jsName} = __cell(${iVar});\n${body}\n} }`
            : c`{ let ${sVar} = ${step}; let ${lVar} = ${limit}; for (let ${bFirst.jsName} = ${start}; ${sVar} >= 0 ? ${bFirst.jsName} <= ${lVar} : ${bFirst.jsName} >= ${lVar}; ${bFirst.jsName} += ${sVar}) {\n__tick();\n${body}\n} }`;
      } else {
        const vars = [firstVar];
        while (eat("op", ",")) {
          vars.push(expect("id").v);
          if (eat("op", ":")) skipTypeAnnotation();
        }
        expect("kw", "in");
        const iter = parseExprList();
        expect("kw", "do");
        loopStack.push({ isRepeat: false, condChunk: null });
        pushBlockScope();
        const varBindings = vars.map((v) => declareVar(v));
        const body = parseBlock(["end"]);
        popScope();
        loopStack.pop();
        expect("kw", "end");
        const row = fresh("_row");
        const assign = cJoin(
          varBindings.map((b, idx) => declBindingChunk(b, `${row}[${idx}]`)),
          " ",
        );
        return c`for (const ${row} of (${iter[0]})) {\n__tick();\n${assign}\n${body}\n}`;
      }
    }
    if (eat("kw", "return")) {
      if (is("eof") || (cur().t === "kw" && ["end", "else", "elseif", "until"].includes(cur().v)) || is("op", ";")) {
        return "return undefined;";
      }
      const vals = parseExprList();
      if (vals.length === 1) return c`return ${vals[0]};`;
      return c`return __mret(${cJoin(vals, ", ")});`;
    }
    if (eat("kw", "break")) return "break;";
    if (eat("kw", "continue")) {
      const curLoop = loopStack.length > 0 ? loopStack[loopStack.length - 1] : null;
      if (curLoop && curLoop.isRepeat) {
        return () => c`{ if (__truthy(${curLoop.condChunk})) break; continue; }`;
      }
      return "continue;";
    }

    // Assignment or Call expression
    const lhs = [parseLhsTarget()];
    if (is("op", "+=") || is("op", "-=") || is("op", "*=") || is("op", "/=")) {
      const op = eat("op").v;
      const rhs = parseExpr();
      return emitLhsAssign(lhs[0], c`(${lhs[0].chunk}) ${op[0]} (${rhs})`);
    }
    while (eat("op", ",")) {
      lhs.push(parseLhsTarget());
    }
    if (eat("op", "=")) {
      const rhs = parseExprList();
      if (lhs.length === 1 && rhs.length === 1) {
        return emitLhsAssign(lhs[0], c`__first(${rhs[0]})`);
      }
      return compileMultiAssign(lhs, rhs, false);
    }
    return c`${lhs[0].chunk};`;
  }

  function compileMultiAssign(lhs, rhs, isDecl) {
    const tmp = fresh("_rhs");
    const lines = [];
    if (rhs.length === 1) {
      lines.push(c`const ${tmp} = __unpackMret(${rhs[0]});`);
      for (let i = 0; i < lhs.length; i++) {
        lines.push(isDecl ? declBindingChunk(lhs[i], `${tmp}[${i}]`) : emitLhsAssign(lhs[i], c`${tmp}[${i}]`));
      }
    } else {
      const evals = rhs.slice(0, -1).map((e) => c`__first(${e})`);
      const lastTmp = fresh("_last");
      lines.push(c`const ${lastTmp} = __unpackMret(${rhs[rhs.length - 1]});`);
      const combined = [...evals];
      for (let i = 0; combined.length < lhs.length; i++) combined.push(`${lastTmp}[${i}]`);
      lines.push(c`const ${tmp} = [${cJoin(combined, ", ")}];`);
      for (let i = 0; i < lhs.length; i++) {
        lines.push(isDecl ? declBindingChunk(lhs[i], `${tmp}[${i}]`) : emitLhsAssign(lhs[i], c`${tmp}[${i}]`));
      }
    }
    return cJoin(lines, " ");
  }

  function parseExprList() {
    const list = [parseExpr()];
    while (eat("op", ",")) list.push(parseExpr());
    return list;
  }

  function parseExpr() {
    return parseOr();
  }
  function parseOr() {
    let e = parseAnd();
    while (eat("kw", "or")) {
      const r = parseAnd();
      const t = fresh("_or");
      e = c`((() => { const ${t} = ${e}; return __truthy(${t}) ? ${t} : ${r}; })())`;
    }
    return e;
  }
  function parseAnd() {
    let e = parseCmp();
    while (eat("kw", "and")) {
      const r = parseCmp();
      const t = fresh("_and");
      e = c`((() => { const ${t} = ${e}; return __truthy(${t}) ? ${r} : ${t}; })())`;
    }
    return e;
  }
  function parseCmp() {
    let e = parseConcat();
    while (cur().t === "op" && ["==", "~=", "<", "<=", ">", ">="].includes(cur().v)) {
      const op = eat("op").v;
      const r = parseConcat();
      const jsOp = op === "~=" ? "!==" : op === "==" ? "===" : op;
      e = c`((__first(${e})) ${jsOp} (__first(${r})))`;
    }
    return e;
  }
  function parseConcat() {
    let e = parseAdd();
    if (eat("op", "..")) {
      const r = parseConcat();
      return c`__concat(${e}, ${r})`;
    }
    return e;
  }
  function parseAdd() {
    let e = parseMul();
    while (cur().t === "op" && (cur().v === "+" || cur().v === "-")) {
      const op = eat("op").v;
      const r = parseMul();
      e = c`(__first(${e}) ${op} __first(${r}))`;
    }
    return e;
  }
  function parseMul() {
    let e = parseUnary();
    while (cur().t === "op" && ["*", "/", "//", "%"].includes(cur().v)) {
      const op = eat("op").v;
      const r = parseUnary();
      if (op === "//") e = c`Math.floor(__first(${e}) / __first(${r}))`;
      else e = c`(__first(${e}) ${op} __first(${r}))`;
    }
    return e;
  }
  function parseUnary() {
    if (eat("kw", "not")) return c`(!__truthy(${parseUnary()}))`;
    if (eat("op", "-")) return c`(-__first(${parseUnary()}))`;
    if (eat("op", "#")) return c`(__len(${parseUnary()}))`;
    return parsePow();
  }
  function parsePow() {
    let e = parsePrimary();
    if (eat("op", "^")) {
      const r = parseUnary();
      return c`Math.pow(__first(${e}), __first(${r}))`;
    }
    if (eat("op", "::")) {
      skipTypeAnnotation();
    }
    return e;
  }
  function parsePrimary() {
    let e = parseSimpleExpr();
    while (true) {
      if (eat("op", ".")) {
        e = c`${e}.${expect("id").v}`;
      } else if (eat("op", "[")) {
        const idx = parseExpr();
        expect("op", "]");
        e = c`${e}[__first(${idx})]`;
      } else if (eat("op", ":")) {
        const method = expect("id").v;
        const args = parseCallArgs();
        const recv = fresh("_recv");
        e = c`((() => { const ${recv} = ${e}; return ${recv}.${method}(${cJoin([recv, ...args], ", ")}); })())`;
      } else if (is("op", "(") || is("op", "{") || is("str")) {
        const args = parseCallArgs();
        e = c`(${e})(${cJoin(args, ", ")})`;
      } else {
        break;
      }
    }
    return e;
  }
  function parseLhsTarget() {
    let info;
    if (eat("op", "(")) {
      const inner = parseExpr();
      expect("op", ")");
      info = { kind: "other", chunk: c`(${inner})` };
    } else {
      const name = expect("id").v;
      const binding = resolveVar(name, true);
      info = { kind: "ident", name, binding, chunk: readBindingChunk(name, binding) };
    }
    while (true) {
      if (eat("op", ".")) {
        const prop = expect("id").v;
        info = { kind: "prop", obj: info.chunk, prop, chunk: c`${info.chunk}.${prop}` };
      } else if (eat("op", "[")) {
        const idx = parseExpr();
        expect("op", "]");
        const key = c`__first(${idx})`;
        info = { kind: "index", obj: info.chunk, key, chunk: c`${info.chunk}[${key}]` };
      } else if (eat("op", ":")) {
        const method = expect("id").v;
        const args = parseCallArgs();
        const recv = fresh("_recv");
        info = {
          kind: "call",
          chunk: c`((() => { const ${recv} = ${info.chunk}; return ${recv}.${method}(${cJoin([recv, ...args], ", ")}); })())`,
        };
      } else if (is("op", "(") || is("op", "{") || is("str")) {
        const args = parseCallArgs();
        info = { kind: "call", chunk: c`(${info.chunk})(${cJoin(args, ", ")})` };
      } else {
        break;
      }
    }
    return info;
  }
  function parseAtomExpr() {
    if (eat("op", "(")) {
      const e = parseExpr();
      expect("op", ")");
      return c`(${e})`;
    }
    const name = expect("id").v;
    const binding = resolveVar(name, true);
    return readBindingChunk(name, binding);
  }
  function parseCallArgs() {
    if (eat("op", "(")) {
      const args = [];
      if (!is("op", ")")) {
        do {
          args.push(parseExpr());
        } while (eat("op", ","));
      }
      expect("op", ")");
      return args;
    }
    if (is("op", "{")) return [parseTable()];
    if (is("str")) return [JSON.stringify(eat("str").v)];
    throw new SyntaxError(`[Luau:${chunkName}] expected call arguments`);
  }
  function parseTable() {
    expect("op", "{");
    const arr = [];
    const kv = [];
    while (!is("op", "}") && !is("eof")) {
      if (eat("op", "[")) {
        const k = parseExpr();
        expect("op", "]");
        expect("op", "=");
        const v = parseExpr();
        kv.push(c`[__first(${k}), __first(${v})]`);
      } else if (is("id") && toks[pos + 1]?.t === "op" && toks[pos + 1]?.v === "=") {
        const k = eat("id").v;
        eat("op", "=");
        const v = parseExpr();
        kv.push(c`[${JSON.stringify(k)}, __first(${v})]`);
      } else {
        arr.push(c`__first(${parseExpr()})`);
      }
      if (!eat("op", ",") && !eat("op", ";")) break;
    }
    expect("op", "}");
    return c`__tbl([${cJoin(arr, ", ")}], [${cJoin(kv, ", ")}])`;
  }
  function parseSimpleExpr() {
    if (eat("kw", "nil")) return "undefined";
    if (eat("kw", "true")) return "true";
    if (eat("kw", "false")) return "false";
    if (eat("op", "...")) return "__mret(...__varargs)";
    if (is("num")) return String(eat("num").v);
    if (is("str")) return JSON.stringify(eat("str").v);
    if (is("op", "{")) return parseTable();
    if (eat("kw", "function")) return parseFuncBody(false);
    if (eat("kw", "if")) {
      const parts = [c`(__truthy(${parseExpr()}) ? (`];
      expect("kw", "then");
      parts.push(c`${parseExpr()}) : `);
      while (eat("kw", "elseif")) {
        parts.push(c`(__truthy(${parseExpr()}) ? (`);
        expect("kw", "then");
        parts.push(c`${parseExpr()}) : `);
      }
      expect("kw", "else");
      parts.push(c`(${parseExpr()}))`);
      return parts;
    }
    return parseAtomExpr();
  }

  const bodyChunks = parseBlock(["eof"]);
  return flattenChunks(bodyChunks);
}

export class LuauWebRuntime {
  constructor() {
    this.modules = new Map();
    this.compiled = new Map();
    this.loadedModules = new Map();
    this.moduleRoots = new Map();
    this.gameState = {};
    this.entityStates = new Map();
    this.autoloadStates = new Map();
    this.busListeners = [];
    this.initializedEntities = new Set();
    this.initializedAutoloads = new Set();
    this.contactLayers = [];
    this.contactMatrixVersion = -1;
    this.interruptLimit = 200000;
    this.memoryLimitBytes = 64 * 1024 * 1024;
    this.maxStepMs = 50;
    this.liveHeapBytes = 0;
    this.heapScanCount = 0;
    this._hookGen = 1;
    this._hookMutated = false;
    this._heapMayShrink = false;
    this._stepPendingDelta = 0;
    this._stepReconciles = 0;
    this._stepFutileShrinks = 0;
    this._budget = null;
    this.mode = "web_luau_transpiler_vm";
  }

  _measureReachableHeap(cap = this.memoryLimitBytes + 1) {
    this.heapScanCount += 1;
    const seen = new WeakSet();
    const stack = [this.gameState];
    for (const v of this.entityStates.values()) stack.push(v);
    for (const v of this.autoloadStates.values()) stack.push(v);
    for (const v of this.loadedModules.values()) stack.push(v);
    // R7-01: Include active event-bus listener callbacks as live roots!
    for (let i = 0; i < this.busListeners.length; i++) {
      stack.push(this.busListeners[i].fn);
    }
    // R3-02: Include every top-level module local variable getter so closure-captured
    // module tables (`local secret = {}`) are accounted for identically to `self.*`!
    for (const getters of this.moduleRoots.values()) {
      for (let i = 0; i < getters.length; i++) {
        try {
          stack.push(getters[i]());
        } catch (_) {}
      }
    }
    let total = 0;
    while (stack.length > 0 && total <= cap) {
      const cur = stack.pop();
      if (cur === null || cur === undefined) continue;
      const t = typeof cur;
      if (t === "string") {
        total += cur.length * 2 + 16;
        continue;
      }
      // R4-01/R6-01/R6-04/R8-01: Traverse each live closure's exact captured upvalue cells
      // attached via `__bindEnv(fn, [cell1, ...])` (never merges dead sibling captures!).
      if (t === "function") {
        if (seen.has(cur)) continue;
        seen.add(cur);
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) {
            stack.push(cells[i]);
          }
        }
        continue;
      }
      if (t !== "object") {
        continue;
      }
      if (seen.has(cur)) continue;
      seen.add(cur);
      // Upvalue cell wrapper costs 0 bytes itself — only forwards to its live `.v` value!
      if (cur[__UPVAL_CELL]) {
        stack.push(cur.v);
        continue;
      }
      const keys = Object.keys(cur);
      total += 64 + keys.length * 64;
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const val = cur[k];
        if (val !== null && val !== undefined) {
          const vt = typeof val;
          if (vt === "string") {
            total += val.length * 2 + 16;
          } else if (vt === "object" || vt === "function") {
            stack.push(val);
          }
        }
      }
    }
    return total;
  }

  setLimits(limits) {
    if (!limits || typeof limits !== "object") return;
    if (Number.isFinite(Number(limits.interrupt_limit)) && Number(limits.interrupt_limit) >= 1000) {
      this.interruptLimit = Math.floor(Number(limits.interrupt_limit));
    }
    if (Number.isFinite(Number(limits.memory_limit_bytes)) && Number(limits.memory_limit_bytes) >= 65536) {
      this.memoryLimitBytes = Math.floor(Number(limits.memory_limit_bytes));
    }
    if (Number.isFinite(Number(limits.max_step_ms)) && Number(limits.max_step_ms) >= 5) {
      this.maxStepMs = Math.floor(Number(limits.max_step_ms));
    }
  }

  checkSyntax(source, name = "chunk") {
    try {
      const jsBody = compileLuauToJs(String(source || ""), String(name || "chunk"));
      new Function(
        "env",
        "__mret",
        "__first",
        "__unpackMret",
        "__truthy",
        "__len",
        "__tbl",
        "__tick",
        "__enter",
        "__exit",
        "__set",
        "__concat",
        "__regRoot",
        "__bindEnv",
        "__rebind",
        "__cell",
        "__setCell",
        `with (env) {\n${jsBody}\n}`,
      );
      return "";
    } catch (err) {
      return String(err?.message || err);
    }
  }

  _beginBudget(pendingDelta = 0) {
    const now = typeof performance !== "undefined" && typeof performance.now === "function"
      ? () => performance.now()
      : () => Date.now();
    this._hookGen += 1;
    __activeHookGen = this._hookGen;
    this._hookMutated = false;
    this._budget = {
      ticks: 0,
      depth: 0,
      maxDepth: 128,
      baseMem: this.liveHeapBytes + pendingDelta,
      tempBytes: 0,
      persistBytes: 0,
      tempStrings: new Map(),
      reconciled: false,
      interruptLimit: this.interruptLimit,
      memoryLimitBytes: this.memoryLimitBytes,
      deadlineMs: now() + this.maxStepMs,
      now,
    };
  }

  _allocTempString(str) {
    const s = String(str);
    this._allocBudget(s.length * 2 + 16, false);
    const b = this._budget;
    if (b && b.tempStrings) {
      b.tempStrings.set(s, (b.tempStrings.get(s) || 0) + 1);
    }
    return s;
  }

  _isPersistentTable(obj) {
    if (!obj || typeof obj !== "object") return false;
    if (obj[__HOOK_GEN] === this._hookGen) return false;
    if (obj[__PERSIST_REFS] === 0) return false;
    return true;
  }

  _recordTempPaid(obj, bytes) {
    if (!obj || typeof obj !== "object" || !this._hookGen || bytes <= 0) return;
    const prev = obj[__TEMP_PAID_GEN] === this._hookGen ? (obj[__TEMP_PAID] || 0) : 0;
    obj[__TEMP_PAID_GEN] = this._hookGen;
    obj[__TEMP_PAID] = prev + bytes;
  }

  _recordWrittenKey(obj, keyStr) {
    if (!obj || typeof obj !== "object" || !this._hookGen) return;
    if (obj[__HOOK_GEN] === this._hookGen) return;
    let ks = obj[__WRITTEN_KEYS_GEN] === this._hookGen ? obj[__WRITTEN_KEYS] : null;
    if (!ks) {
      ks = new Set();
      obj[__WRITTEN_KEYS_GEN] = this._hookGen;
      obj[__WRITTEN_KEYS] = ks;
    }
    ks.add(keyStr);
  }

  _deleteWrittenKey(obj, keyStr) {
    if (!obj || typeof obj !== "object" || !this._hookGen) return;
    if (obj[__WRITTEN_KEYS_GEN] === this._hookGen && obj[__WRITTEN_KEYS]) {
      obj[__WRITTEN_KEYS].delete(keyStr);
    }
  }

  _shiftWrittenKeys(obj, pos, delta, n, insertedIsStr = false) {
    if (!obj || typeof obj !== "object" || !this._hookGen) return;
    if (obj[__HOOK_GEN] === this._hookGen) return;
    const hasSet = obj[__WRITTEN_KEYS_GEN] === this._hookGen && obj[__WRITTEN_KEYS];
    if (!hasSet && !insertedIsStr) return;
    const next = new Set();
    if (hasSet) {
      for (const k of obj[__WRITTEN_KEYS]) {
        const idx = __canonicalArrayIndex(k, n);
        if (idx >= 1) {
          if (delta > 0 && idx >= pos) next.add(String(idx + delta));
          else if (delta < 0) {
            if (idx === pos) continue;
            if (idx > pos) next.add(String(idx + delta));
            else next.add(k);
          } else next.add(k);
        } else {
          next.add(k);
        }
      }
    }
    if (insertedIsStr) next.add(String(pos));
    obj[__WRITTEN_KEYS_GEN] = this._hookGen;
    obj[__WRITTEN_KEYS] = next;
  }

  _endBudget(_threw = false) {
    const b = this._budget;
    this._budget = null;
    __activeHookGen = 0;
    const persistDelta = b ? Math.max(0, b.persistBytes) : 0;
    if (persistDelta > 0) {
      // R5-02: Only add ACTUAL persistent growth (NEVER dead hook-local `tempBytes`!)
      // into `_stepPendingDelta`, eliminating false mid-step quota rejections in mixed workloads!
      this._stepPendingDelta += persistDelta;
    }
    return persistDelta;
  }

  _promoteDryInto(rootVal, state) {
    const b = this._budget;
    const { undoMap, usedTempStrings } = state;
    const accountString = (str, allowTemp) => {
      const sBytes = str.length * 2 + 16;
      if (allowTemp && b && b.tempStrings) {
        const avail = (b.tempStrings.get(str) || 0) - (usedTempStrings.get(str) || 0);
        if (avail > 0) {
          usedTempStrings.set(str, (usedTempStrings.get(str) || 0) + 1);
          state.fromTempBytes += sBytes;
          return;
        }
      }
      state.newChargeBytes += sBytes;
    };
    const saveUndo = (obj) => {
      if (!undoMap.has(obj)) {
        undoMap.set(obj, {
          prevGen: obj[__HOOK_GEN],
          prevRefs: obj[__PERSIST_REFS],
          prevPaid: obj[__TEMP_PAID],
          prevPaidGen: obj[__TEMP_PAID_GEN],
          prevWritten: obj[__WRITTEN_KEYS],
          prevWrittenGen: obj[__WRITTEN_KEYS_GEN],
        });
      }
    };
    if (rootVal === null || rootVal === undefined) return;
    if (typeof rootVal === "string") {
      // R9-02: Only deduct from `b.tempBytes` if this exact string was allocated
      // into THIS hook's `b.tempStrings` (never deduct revived/literal strings!).
      accountString(rootVal, true);
      return;
    }
    if (typeof rootVal !== "object" && typeof rootVal !== "function") return;
    const hookGen = this._hookGen;
    const seen = new WeakSet();
    const stack = [rootVal];
    while (stack.length > 0) {
      const cur = stack.pop();
      if (cur === null || cur === undefined) continue;
      const t = typeof cur;
      if (t === "string") {
        accountString(cur, false);
        continue;
      }
      if (t === "function") {
        if (typeof cur[__PERSIST_REFS] === "number" && cur[__PERSIST_REFS] > 0) {
          saveUndo(cur);
          cur[__PERSIST_REFS] += 1;
          continue;
        }
        if (seen.has(cur)) continue;
        seen.add(cur);
        saveUndo(cur);
        cur[__PERSIST_REFS] = 1;
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) stack.push(cells[i]);
        }
        continue;
      }
      if (t !== "object") continue;
      if (cur[__UPVAL_CELL]) {
        if (typeof cur[__PERSIST_REFS] === "number" && cur[__PERSIST_REFS] > 0) {
          saveUndo(cur);
          cur[__PERSIST_REFS] += 1;
          continue;
        }
        if (seen.has(cur)) continue;
        seen.add(cur);
        const cellValFresh = cur[__HOOK_GEN] === hookGen || cur[__VAL_GEN] === hookGen;
        saveUndo(cur);
        cur[__HOOK_GEN] = 0;
        cur[__PERSIST_REFS] = 1;
        const cv = cur.v;
        if (typeof cv === "string") {
          // R9-02: A string held inside a revived closure's cell is ONLY eligible
          // for temp deduction if the cell's value was assigned in THIS hook AND in `b.tempStrings`!
          accountString(cv, cellValFresh);
        } else if ((typeof cv === "object" && cv !== null) || typeof cv === "function") {
          stack.push(cv);
        }
        continue;
      }
      const isFresh = cur[__HOOK_GEN] === hookGen;
      if (!isFresh) {
        if (typeof cur[__PERSIST_REFS] === "number") {
          if (cur[__PERSIST_REFS] > 0) {
            saveUndo(cur);
            cur[__PERSIST_REFS] += 1;
            continue;
          }
          // 0-ref old object being revived!
        } else {
          continue;
        }
      }
      if (seen.has(cur)) continue;
      seen.add(cur);
      // R10-01 + R10-03: Transfer ONLY the exact bytes ACTUALLY paid into THIS hook's
      // `b.tempBytes` for `cur` (recorded via `[__TEMP_PAID]`), preventing unpaid bridge
      // tables from wiping unrelated temp tables AND preventing detached-table new slots
      // from being double-charged on reattach!
      const paid = cur[__TEMP_PAID_GEN] === hookGen ? (cur[__TEMP_PAID] || 0) : 0;
      const writtenKeys = !isFresh && cur[__WRITTEN_KEYS_GEN] === hookGen ? cur[__WRITTEN_KEYS] : null;
      saveUndo(cur);
      cur[__HOOK_GEN] = 0;
      cur[__PERSIST_REFS] = 1;
      cur[__TEMP_PAID] = 0;
      cur[__TEMP_PAID_GEN] = 0;
      cur[__WRITTEN_KEYS] = undefined;
      cur[__WRITTEN_KEYS_GEN] = 0;
      const keys = Object.keys(cur);
      const nodeBytes = 64 + keys.length * 64;
      const fromTempNode = Math.min(nodeBytes, paid);
      state.fromTempBytes += fromTempNode;
      state.newChargeBytes += nodeBytes - fromTempNode;
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const val = cur[k];
        if (val !== null && val !== undefined) {
          const vt = typeof val;
          if (vt === "string") {
            const allowStrTemp = isFresh || (writtenKeys !== null && writtenKeys.has(k));
            accountString(val, allowStrTemp);
          } else if (vt === "object" || vt === "function") {
            stack.push(val);
          }
        }
      }
    }
  }

  _promoteDry(rootVal) {
    const state = { undoMap: new Map(), usedTempStrings: new Map(), fromTempBytes: 0, newChargeBytes: 0 };
    this._promoteDryInto(rootVal, state);
    return state;
  }

  _rollbackPromote(undoMap) {
    for (const [obj, prev] of undoMap.entries()) {
      if (prev.prevGen === undefined) delete obj[__HOOK_GEN];
      else obj[__HOOK_GEN] = prev.prevGen;
      if (prev.prevRefs === undefined) delete obj[__PERSIST_REFS];
      else obj[__PERSIST_REFS] = prev.prevRefs;
      if (prev.prevPaid === undefined) delete obj[__TEMP_PAID];
      else obj[__TEMP_PAID] = prev.prevPaid;
      if (prev.prevPaidGen === undefined) delete obj[__TEMP_PAID_GEN];
      else obj[__TEMP_PAID_GEN] = prev.prevPaidGen;
      if (prev.prevWritten === undefined) delete obj[__WRITTEN_KEYS];
      else obj[__WRITTEN_KEYS] = prev.prevWritten;
      if (prev.prevWrittenGen === undefined) delete obj[__WRITTEN_KEYS_GEN];
      else obj[__WRITTEN_KEYS_GEN] = prev.prevWrittenGen;
    }
  }

  _estimateLocalCycleCredit(rootObj, simRefs, replacedEdge = null) {
    const getRef = (x) => (simRefs.has(x) ? simRefs.get(x) : x[__PERSIST_REFS]);
    const sub = new Map();
    const queued = new Set([rootObj]);
    const queue = [rootObj];
    while (queue.length > 0) {
      const cur = queue.pop();
      if (sub.has(cur)) continue;
      if (sub.size >= 256) return { freed: 0, collected: false };
      const r = getRef(cur);
      const isHostRoot = typeof r !== "number";
      if (!isHostRoot && r <= 0) return { freed: 0, collected: false };
      const edges = [];
      if (typeof cur === "function") {
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) {
            const v = cells[i];
            if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
          }
        }
      } else if (cur[__UPVAL_CELL]) {
        // R10-04: Omit the specific about-to-be-replaced upvalue cell edge during pre-commit estimation!
        if (!(replacedEdge && replacedEdge.kind === "cell" && cur === replacedEdge.cell)) {
          const v = cur.v;
          if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
        }
      } else {
        // R10-04: Omit ONLY the specific about-to-be-replaced property edge (`slot["side"]`),
        // keeping all parallel alias keys and new-graph refcount bumps intact!
        const skipKey = replacedEdge && replacedEdge.kind === "prop" && cur === replacedEdge.obj ? replacedEdge.key : null;
        const keys = Object.keys(cur);
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          if (k === skipKey) continue;
          const v = cur[k];
          if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
        }
      }
      sub.set(cur, { rem: isHostRoot ? Infinity : r, edges });
      for (let i = 0; i < edges.length; i++) {
        const dst = edges[i];
        if (!sub.has(dst) && !queued.has(dst)) {
          queued.add(dst);
          queue.push(dst);
        }
      }
    }
    for (const entry of sub.values()) {
      for (let i = 0; i < entry.edges.length; i++) {
        const target = sub.get(entry.edges[i]);
        if (target && Number.isFinite(target.rem)) target.rem -= 1;
      }
    }
    const live = new Set();
    const liveQueue = [];
    for (const [node, entry] of sub.entries()) {
      if (entry.rem > 0) {
        live.add(node);
        liveQueue.push(node);
      }
    }
    while (liveQueue.length > 0) {
      const n = liveQueue.pop();
      const entry = sub.get(n);
      for (let i = 0; i < entry.edges.length; i++) {
        const dst = entry.edges[i];
        if (sub.has(dst) && !live.has(dst)) {
          live.add(dst);
          liveQueue.push(dst);
        }
      }
    }
    if (live.size === sub.size) return { freed: 0, collected: false };
    let freed = 0;
    for (const [node, entry] of sub.entries()) {
      if (live.has(node)) continue;
      for (let i = 0; i < entry.edges.length; i++) {
        const dst = entry.edges[i];
        if (live.has(dst)) {
          const dr = getRef(dst);
          if (typeof dr === "number" && dr > 0) simRefs.set(dst, dr - 1);
        }
      }
      simRefs.set(node, 0);
      if (typeof node === "object" && !node[__UPVAL_CELL]) {
        const keys = Object.keys(node);
        freed += 64 + keys.length * 64;
        for (let i = 0; i < keys.length; i++) {
          const v = node[keys[i]];
          if (typeof v === "string") freed += v.length * 2 + 16;
        }
      } else if (typeof node === "object" && node[__UPVAL_CELL]) {
        if (typeof node.v === "string") freed += node.v.length * 2 + 16;
      }
    }
    return { freed, collected: true };
  }

  _estimateDetachCredit(oldVal, replacedEdge = null) {
    if (oldVal === null || oldVal === undefined) return { freed: 0, mayShrink: false };
    if (typeof oldVal === "string") return { freed: oldVal.length * 2 + 16, mayShrink: false };
    if (typeof oldVal !== "object" && typeof oldVal !== "function") return { freed: 0, mayShrink: false };
    const initRef = oldVal[__PERSIST_REFS];
    if (typeof initRef !== "number" || initRef <= 0) return { freed: 0, mayShrink: true };
    const simRefs = new Map();
    const getRef = (x) => (simRefs.has(x) ? simRefs.get(x) : x[__PERSIST_REFS]);
    let freed = 0;
    let mayShrink = false;
    const nextRootRef = initRef - 1;
    simRefs.set(oldVal, nextRootRef);
    if (nextRootRef > 0) {
      const cyc = this._estimateLocalCycleCredit(oldVal, simRefs, replacedEdge);
      if (cyc.collected) freed += cyc.freed;
      else mayShrink = true;
      return { freed, mayShrink };
    }
    const seen = new WeakSet();
    const stack = [oldVal];
    const decChild = (v) => {
      if (typeof v === "string") {
        freed += v.length * 2 + 16;
      } else if ((typeof v === "object" && v !== null) || typeof v === "function") {
        const r = getRef(v);
        if (typeof r === "number" && r > 0) {
          const nr = r - 1;
          simRefs.set(v, nr);
          if (nr === 0) stack.push(v);
          else {
            const cyc = this._estimateLocalCycleCredit(v, simRefs, replacedEdge);
            if (cyc.collected) freed += cyc.freed;
            else mayShrink = true;
          }
        } else {
          mayShrink = true;
        }
      }
    };
    while (stack.length > 0) {
      const cur = stack.pop();
      if (cur === null || cur === undefined || seen.has(cur)) continue;
      const t = typeof cur;
      if (t !== "object" && t !== "function") continue;
      seen.add(cur);
      if (t === "function") {
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) decChild(cells[i]);
        }
        continue;
      }
      if (cur[__UPVAL_CELL]) {
        decChild(cur.v);
        continue;
      }
      const keys = Object.keys(cur);
      freed += 64 + keys.length * 64;
      for (let i = 0; i < keys.length; i++) {
        decChild(cur[keys[i]]);
      }
    }
    return { freed, mayShrink };
  }

  _commitDryBudget(dry, extraSlotBytes) {
    const b = this._budget;
    if (b) {
      const tempDeduct = Math.min(b.tempBytes, dry.fromTempBytes);
      if (tempDeduct > 0) b.tempBytes -= tempDeduct;
      const totalPersistAdd = extraSlotBytes + dry.fromTempBytes + dry.newChargeBytes;
      if (totalPersistAdd > 0) b.persistBytes += totalPersistAdd;
      if (b.tempStrings && dry.usedTempStrings.size > 0) {
        for (const [s, count] of dry.usedTempStrings.entries()) {
          const rem = (b.tempStrings.get(s) || 0) - count;
          if (rem > 0) b.tempStrings.set(s, rem);
          else b.tempStrings.delete(s);
        }
      }
    } else {
      const totalPersistAdd = extraSlotBytes + dry.fromTempBytes + dry.newChargeBytes;
      if (totalPersistAdd > 0) this.liveHeapBytes += totalPersistAdd;
    }
  }

  // R9-01/02/03 + R10-01/03/04: Two-phase atomic persistent graph transaction:
  // 1) Dry-run promote `newVal` (reversibly bumping shared refcounts for R7-02 overlap safety).
  // 2) If gross delta would exceed budget, compute edge-aware read-only reclaimable bytes from `oldVal`.
  // 3) If still over budget (after optional bounded reconcile on pre-write roots), roll back ALL
  //    metadata changes and throw BEFORE mutating any JS root/cell/field (R9-01 atomicity!).
  // 4) Otherwise commit the write, update counters/tempStrings, and detach `oldVal`.
  _transactPersistWrite(oldVal, newVal, extraSlotBytes, commitWriteFn, replacedEdge = null) {
    const b = this._budget;
    const limit = b ? b.memoryLimitBytes : this.memoryLimitBytes;
    const oldHeap = __isHeapVal(oldVal);
    const newHeap = __isHeapVal(newVal);
    const dry = newHeap
      ? this._promoteDry(newVal)
      : { undoMap: new Map(), usedTempStrings: new Map(), fromTempBytes: 0, newChargeBytes: 0 };
    const tempDeduct = b ? Math.min(b.tempBytes, dry.fromTempBytes) : 0;
    const grossDelta = extraSlotBytes + dry.newChargeBytes + (dry.fromTempBytes - tempDeduct);
    const currentMem = b ? b.baseMem + b.persistBytes + b.tempBytes : this.liveHeapBytes;
    let netDelta = grossDelta;
    let simMayShrink = false;
    if (grossDelta > 0 && currentMem + grossDelta > limit) {
      if (oldHeap) {
        const est = this._estimateDetachCredit(oldVal, replacedEdge);
        netDelta = grossDelta - est.freed;
        simMayShrink = est.mayShrink;
      }
      let projected = currentMem + netDelta;
      if (projected > limit && b && !b.reconciled) {
        const canReconcile = (this._heapMayShrink || this._stepPendingDelta > 0 || simMayShrink) && this._stepReconciles < 4;
        if (b.tempBytes + netDelta <= limit && canReconcile) {
          b.reconciled = true;
          this._stepReconciles += 1;
          const exactLive = this._measureReachableHeap(limit + 1);
          this.liveHeapBytes = exactLive;
          this._stepPendingDelta = 0;
          this._heapMayShrink = false;
          b.baseMem = exactLive;
          b.persistBytes = 0;
          projected = b.baseMem + b.persistBytes + b.tempBytes + netDelta;
        }
      }
      if (projected > limit) {
        this._rollbackPromote(dry.undoMap);
        throw new Error(`Luau memory budget exceeded (${limit} bytes)`);
      }
    }
    // Budget approved — commit write & accounting atomically!
    if (commitWriteFn) commitWriteFn();
    this._hookMutated = true;
    this._commitDryBudget(dry, extraSlotBytes);
    if (oldHeap) {
      this._detachPersist(oldVal);
    }
  }

  // R10-02: Atomic multi-root batch promotion for module registration so a failure on ANY
  // root rolls back ALL refcount increments made by earlier roots in the same module!
  _transactPersistBatch(roots, commitWriteFn) {
    const b = this._budget;
    const limit = b ? b.memoryLimitBytes : this.memoryLimitBytes;
    const dry = { undoMap: new Map(), usedTempStrings: new Map(), fromTempBytes: 0, newChargeBytes: 0 };
    for (let i = 0; i < roots.length; i++) {
      if (__isHeapVal(roots[i])) {
        this._promoteDryInto(roots[i], dry);
      }
    }
    const tempDeduct = b ? Math.min(b.tempBytes, dry.fromTempBytes) : 0;
    const grossDelta = dry.newChargeBytes + (dry.fromTempBytes - tempDeduct);
    const currentMem = b ? b.baseMem + b.persistBytes + b.tempBytes : this.liveHeapBytes;
    if (grossDelta > 0 && currentMem + grossDelta > limit) {
      let projected = currentMem + grossDelta;
      if (projected > limit && b && !b.reconciled) {
        const canReconcile = (this._heapMayShrink || this._stepPendingDelta > 0) && this._stepReconciles < 4;
        if (b.tempBytes + grossDelta <= limit && canReconcile) {
          b.reconciled = true;
          this._stepReconciles += 1;
          const exactLive = this._measureReachableHeap(limit + 1);
          this.liveHeapBytes = exactLive;
          this._stepPendingDelta = 0;
          this._heapMayShrink = false;
          b.baseMem = exactLive;
          b.persistBytes = 0;
          projected = b.baseMem + b.persistBytes + b.tempBytes + grossDelta;
        }
      }
      if (projected > limit) {
        this._rollbackPromote(dry.undoMap);
        throw new Error(`Luau memory budget exceeded (${limit} bytes)`);
      }
    }
    if (commitWriteFn) commitWriteFn();
    this._hookMutated = true;
    this._commitDryBudget(dry, 0);
  }

  _promoteToPersist(rootVal) {
    if (rootVal === null || rootVal === undefined) return;
    if (!__isHeapVal(rootVal)) return;
    this._transactPersistWrite(undefined, rootVal, 0, null);
  }

  _tryCollectLocalCycle(rootObj) {
    // R7-03 + R8-03: Bounded Bacon-Rajan local trial-deletion ONLY on `rootObj`'s own subgraph
    // (<= 256 UNIQUE nodes; pop & skip duplicates BEFORE checking cap, plus enqueue dedup!).
    const sub = new Map();
    const queued = new Set([rootObj]);
    const queue = [rootObj];
    while (queue.length > 0) {
      const cur = queue.pop();
      if (sub.has(cur)) continue;
      if (sub.size >= 256) return false;
      const r = cur[__PERSIST_REFS];
      const isHostRoot = typeof r !== "number";
      if (!isHostRoot && r <= 0) {
        return false;
      }
      const edges = [];
      if (typeof cur === "function") {
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) {
            const v = cells[i];
            if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
          }
        }
      } else if (cur[__UPVAL_CELL]) {
        const v = cur.v;
        if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
      } else {
        const keys = Object.keys(cur);
        for (let i = 0; i < keys.length; i++) {
          const v = cur[keys[i]];
          if ((typeof v === "object" && v !== null) || typeof v === "function") edges.push(v);
        }
      }
      sub.set(cur, { rem: isHostRoot ? Infinity : r, edges });
      for (let i = 0; i < edges.length; i++) {
        const dst = edges[i];
        if (!sub.has(dst) && !queued.has(dst)) {
          queued.add(dst);
          queue.push(dst);
        }
      }
    }
    // Subtract all internal edges inside `sub` (Bacon-Rajan local trial deletion)
    for (const entry of sub.values()) {
      for (let i = 0; i < entry.edges.length; i++) {
        const target = sub.get(entry.edges[i]);
        if (target && Number.isFinite(target.rem)) target.rem -= 1;
      }
    }
    // Mark all nodes with remaining external refs (`rem > 0`) and anything reachable from them as live!
    const live = new Set();
    const liveQueue = [];
    for (const [node, entry] of sub.entries()) {
      if (entry.rem > 0) {
        live.add(node);
        liveQueue.push(node);
      }
    }
    while (liveQueue.length > 0) {
      const n = liveQueue.pop();
      const entry = sub.get(n);
      for (let i = 0; i < entry.edges.length; i++) {
        const dst = entry.edges[i];
        if (sub.has(dst) && !live.has(dst)) {
          live.add(dst);
          liveQueue.push(dst);
        }
      }
    }
    if (live.size === sub.size) return false;
    // Every node in `sub \ live` is 100% proven isolated garbage! Free locally & update live edges.
    let freed = 0;
    for (const [node, entry] of sub.entries()) {
      if (live.has(node)) continue;
      for (let i = 0; i < entry.edges.length; i++) {
        const dst = entry.edges[i];
        if (live.has(dst) && typeof dst[__PERSIST_REFS] === "number" && dst[__PERSIST_REFS] > 0) {
          dst[__PERSIST_REFS] -= 1;
        }
      }
      node[__PERSIST_REFS] = 0;
      if (typeof node === "object" && !node[__UPVAL_CELL]) {
        const keys = Object.keys(node);
        freed += 64 + keys.length * 64;
        for (let i = 0; i < keys.length; i++) {
          const v = node[keys[i]];
          if (typeof v === "string") freed += v.length * 2 + 16;
        }
      } else if (typeof node === "object" && node[__UPVAL_CELL]) {
        if (typeof node.v === "string") freed += node.v.length * 2 + 16;
      }
    }
    if (freed > 0) this._creditPersistentBytes(freed);
    return true;
  }

  _detachPersist(oldVal) {
    if (oldVal === null || oldVal === undefined) return;
    if (typeof oldVal === "string") {
      this._creditPersistentBytes(oldVal.length * 2 + 16);
      return;
    }
    if (typeof oldVal !== "object" && typeof oldVal !== "function") return;
    if (typeof oldVal[__PERSIST_REFS] !== "number" || oldVal[__PERSIST_REFS] <= 0) {
      this._heapMayShrink = true;
      return;
    }
    oldVal[__PERSIST_REFS] -= 1;
    if (oldVal[__PERSIST_REFS] > 0) {
      if (!this._tryCollectLocalCycle(oldVal)) {
        this._heapMayShrink = true;
      }
      return;
    }
    // R6-05/R7-03/R8-01: Sole-owned persistent subgraph (objects, cells, AND closures!) dropped to 0 refs:
    // reclaim its exact bytes locally in O(|oldVal|) with ZERO full-heap scan!
    const seen = new WeakSet();
    const stack = [oldVal];
    let freed = 0;
    const decChild = (v) => {
      if (typeof v === "string") {
        freed += v.length * 2 + 16;
      } else if ((typeof v === "object" && v !== null) || typeof v === "function") {
        if (typeof v[__PERSIST_REFS] === "number" && v[__PERSIST_REFS] > 0) {
          v[__PERSIST_REFS] -= 1;
          if (v[__PERSIST_REFS] === 0) stack.push(v);
          else if (!this._tryCollectLocalCycle(v)) this._heapMayShrink = true;
        } else {
          this._heapMayShrink = true;
        }
      }
    };
    while (stack.length > 0) {
      const cur = stack.pop();
      if (cur === null || cur === undefined || seen.has(cur)) continue;
      const t = typeof cur;
      if (t !== "object" && t !== "function") continue;
      seen.add(cur);
      if (t === "function") {
        const cells = cur[__SPLAX_ENV];
        if (Array.isArray(cells)) {
          for (let i = 0; i < cells.length; i++) decChild(cells[i]);
        }
        continue;
      }
      if (cur[__UPVAL_CELL]) {
        decChild(cur.v);
        continue;
      }
      const keys = Object.keys(cur);
      freed += 64 + keys.length * 64;
      for (let i = 0; i < keys.length; i++) {
        decChild(cur[keys[i]]);
      }
    }
    if (freed > 0) {
      this._creditPersistentBytes(freed);
    }
  }

  _creditPersistentBytes(bytes) {
    let rem = Math.max(0, bytes);
    const b = this._budget;
    if (b && b.persistBytes > 0) {
      const take = Math.min(b.persistBytes, rem);
      b.persistBytes -= take;
      rem -= take;
    }
    if (rem > 0 && this._stepPendingDelta > 0) {
      const take = Math.min(this._stepPendingDelta, rem);
      this._stepPendingDelta -= take;
      if (b) b.baseMem = Math.max(0, b.baseMem - take);
      rem -= take;
    }
    if (rem > 0 && this.liveHeapBytes > 0) {
      const take = Math.min(this.liveHeapBytes, rem);
      this.liveHeapBytes -= take;
      if (b) b.baseMem = Math.max(0, b.baseMem - take);
    }
  }

  _tickBudget() {
    const b = this._budget;
    if (!b) return;
    b.ticks += 1;
    if (b.ticks > b.interruptLimit) {
      throw new Error(`Luau execution budget exceeded (${b.interruptLimit} safepoints — possible infinite loop)`);
    }
    if ((b.ticks & 255) === 0 && b.now() > b.deadlineMs) {
      throw new Error(`Luau execution time budget exceeded (${this.maxStepMs}ms)`);
    }
  }

  _allocBudget(bytes, isPersist = false) {
    if (!Number.isFinite(bytes) || bytes <= 0) return;
    const b = this._budget;
    const limit = b ? b.memoryLimitBytes : this.memoryLimitBytes;
    let next = (b ? b.baseMem + b.persistBytes + b.tempBytes : this.liveHeapBytes) + bytes;
    if (next > limit && b && !b.reconciled) {
      // R6-03: Only unattached `tempBytes` (not already-attached `persistBytes` which `_measureReachableHeap`
      // will include in `exactLive`!) needs to fit under `limit` on its own.
      const hookTempPlusNew = b.tempBytes + bytes;
      // R6-05: Strict O(1) per-step ceiling across ALL mid-step reconciles (`_stepReconciles < 4`);
      // sole-owned rotation (`bag = {}`) already reclaims locally via `_detachPersist` with 0 scans!
      const canReconcile = (this._heapMayShrink || this._stepPendingDelta > 0) && this._stepReconciles < 4;
      if (hookTempPlusNew <= limit && canReconcile) {
        b.reconciled = true;
        this._stepReconciles += 1;
        const exactLive = this._measureReachableHeap(limit + 1);
        this.liveHeapBytes = exactLive;
        this._stepPendingDelta = 0;
        this._heapMayShrink = false;
        b.baseMem = exactLive;
        // R6-03: `exactLive` ALREADY includes all persistent writes made earlier in this hook;
        // reset `b.persistBytes = 0` so those bytes are NEVER double-counted!
        b.persistBytes = 0;
        next = b.baseMem + b.persistBytes + b.tempBytes + bytes;
      }
    }
    if (next > limit) {
      throw new Error(`Luau memory budget exceeded (${limit} bytes)`);
    }
    if (b) {
      if (isPersist) b.persistBytes += bytes;
      else b.tempBytes += bytes;
    } else {
      this.liveHeapBytes = next;
    }
  }

  _creditPrimitiveSlotFreed() {
    this._creditPersistentBytes(64);
  }

  _enterBudget() {
    const b = this._budget;
    if (!b) return;
    b.depth += 1;
    if (b.depth > b.maxDepth) {
      throw new Error(`Luau recursion depth budget exceeded (max ${b.maxDepth})`);
    }
    this._tickBudget();
  }

  _exitBudget() {
    const b = this._budget;
    if (b && b.depth > 0) b.depth -= 1;
  }

  registerModule(name, source) {
    const key = String(name || "");
    this.modules.set(key, String(source || ""));
    this.compiled.delete(key);
    this.loadedModules.delete(key);
    this.moduleRoots.delete(key);
  }

  reset(keepAutoloads, _seed) {
    this.entityStates.clear();
    this.initializedEntities.clear();
    this._stepPendingDelta = 0;
    this._stepReconciles = 0;
    this._stepFutileShrinks = 0;
    this._heapMayShrink = false;
    if (!keepAutoloads) {
      this.gameState = {};
      this.autoloadStates.clear();
      this.initializedAutoloads.clear();
      this.loadedModules.clear();
      this.moduleRoots.clear();
      this.busListeners = [];
      this.liveHeapBytes = 0;
    } else {
      this.busListeners = this.busListeners.filter((l) => l.persistent);
      this.liveHeapBytes = this._measureReachableHeap(this.memoryLimitBytes + 1);
    }
  }

  _compileModule(name, logs, sourceTag) {
    if (this.loadedModules.has(name)) return this.loadedModules.get(name);
    const src = this.modules.get(name);
    if (src === undefined) return null;
    try {
      let fn = this.compiled.get(name);
      if (!fn) {
        const jsBody = compileLuauToJs(src, name);
        fn = new Function(
          "env",
          "__mret",
          "__first",
          "__unpackMret",
          "__truthy",
          "__len",
          "__tbl",
          "__tick",
          "__enter",
          "__exit",
          "__set",
          "__concat",
          "__regRoot",
          "__bindEnv",
          "__rebind",
          "__cell",
          "__setCell",
          `with (env) {\n${jsBody}\n}`,
        );
        this.compiled.set(name, fn);
      }
      const rootGetters = [];
      const regRootFn = (getter) => {
        if (typeof getter === "function") rootGetters.push(getter);
      };
      const allocTempFn = (bytes) => this._allocBudget(bytes, false);
      const tableHooks = {
        onAllocString: (s) => this._allocTempString(s),
        onInsert: (t, insertedVal, pos = 1, n = 0) => {
          const isPersist = this._isPersistentTable(t);
          if (!isPersist) {
            this._allocBudget(64, false);
            this._recordTempPaid(t, 64);
            this._shiftWrittenKeys(t, pos, +1, n, typeof insertedVal === "string");
            return;
          }
          this._transactPersistWrite(undefined, insertedVal, 64, null);
        },
        onRemove: (t, removedVal, pos = 1, n = 0) => {
          if (this._isPersistentTable(t)) {
            this._creditPrimitiveSlotFreed();
            if (__isHeapVal(removedVal)) {
              this._hookMutated = true;
              this._detachPersist(removedVal);
            }
          } else {
            this._shiftWrittenKeys(t, pos, -1, n, false);
          }
        },
        onClear: (t, deletedCount, deletedVals) => {
          if (this._isPersistentTable(t)) {
            this._hookMutated = true;
            // R7-03: Credit exact removed slot & value bytes locally on `table.clear(t)`
            // so 128 entities repeatedly clearing & refilling never exhaust reconcile budget!
            if (deletedCount > 0) {
              this._creditPersistentBytes(deletedCount * 64);
            }
            if (Array.isArray(deletedVals)) {
              for (let i = 0; i < deletedVals.length; i++) {
                if (__isHeapVal(deletedVals[i])) {
                  this._detachPersist(deletedVals[i]);
                }
              }
            }
          } else if (t && typeof t === "object") {
            t[__WRITTEN_KEYS] = undefined;
            t[__WRITTEN_KEYS_GEN] = 0;
          }
        },
        onSort: (t, sortedEntries, n) => {
          // R11-01: Remap `[__WRITTEN_KEYS]` for indices `1..n` to follow sorted elements,
          // preserving non-array hash keys and indices `> n`!
          if (!t || typeof t !== "object" || this._isPersistentTable(t)) return;
          if (!this._hookGen || t[__HOOK_GEN] === this._hookGen) return;
          if (t[__WRITTEN_KEYS_GEN] !== this._hookGen || !t[__WRITTEN_KEYS]) return;
          const prev = t[__WRITTEN_KEYS];
          const next = new Set();
          for (const k of prev) {
            if (__canonicalArrayIndex(k, n) < 0) {
              next.add(k);
            }
          }
          for (let i = 0; i < n; i++) {
            if (prev.has(String(sortedEntries[i].origIdx))) {
              next.add(String(i + 1));
            }
          }
          t[__WRITTEN_KEYS] = next;
        },
      };
      const rebindFn = (oldVal, newVal) => {
        if (oldVal === newVal) return;
        // R5-05: Pure scalar counter updates (`count = count + 1`) have ZERO heap impact!
        const oldHeap = __isHeapVal(oldVal);
        const newHeap = __isHeapVal(newVal);
        if (!oldHeap && !newHeap) return;
        this._transactPersistWrite(oldVal, newVal, 0, null);
      };
      const setCellFn = (cell, newVal) => {
        const oldVal = cell.v;
        if (oldVal === newVal) return;
        const isPersist = typeof cell[__PERSIST_REFS] === "number" && cell[__PERSIST_REFS] > 0;
        if (!isPersist) {
          cell.v = newVal;
          if (this._hookGen) cell[__VAL_GEN] = this._hookGen;
          return;
        }
        const oldHeap = __isHeapVal(oldVal);
        const newHeap = __isHeapVal(newVal);
        if (!oldHeap && !newHeap) {
          cell.v = newVal;
          return;
        }
        this._transactPersistWrite(
          oldVal,
          newVal,
          0,
          () => {
            cell.v = newVal;
          },
          { kind: "cell", cell },
        );
      };
      const env = __makeStdlib(logs, () => sourceTag.value, (reqName) => {
        const norm = reqName.replace(/^@game\//, "").replace(/\.luau$/, "");
        return this._compileModule(norm, logs, sourceTag) || {};
      }, allocTempFn, tableHooks);
      const allocTbl = (arr, kv) => __tbl(arr, kv, allocTempFn, this._hookGen);
      const tickFn = () => this._tickBudget();
      const enterFn = () => this._enterBudget();
      const exitFn = () => this._exitBudget();
      const setFn = (obj, key, val) => {
        if (!obj || typeof obj !== "object") {
          obj[key] = val;
          return;
        }
        const isPersist = this._isPersistentTable(obj);
        const hadKey = Object.prototype.hasOwnProperty.call(obj, key);
        const isNil = val === undefined || val === null;
        // R6-02: In Luau, assigning `nil` deletes the key from the table (`delete obj[key]`).
        // Assigning `nil` to a missing key is a strict no-op (never creates a slot or double-credits!).
        if (isNil) {
          if (!hadKey) return;
          const prevVal = obj[key];
          delete obj[key];
          if (isPersist) {
            this._creditPrimitiveSlotFreed();
            if (__isHeapVal(prevVal)) {
              this._hookMutated = true;
              this._detachPersist(prevVal);
            }
          } else {
            this._deleteWrittenKey(obj, String(key));
          }
          return;
        }
        if (!isPersist) {
          if (!hadKey) {
            this._allocBudget(64, false);
            this._recordTempPaid(obj, 64);
          }
          obj[key] = val;
          if (typeof val === "string") {
            this._recordWrittenKey(obj, String(key));
          } else {
            this._deleteWrittenKey(obj, String(key));
          }
          return;
        }
        const prevVal = hadKey ? obj[key] : undefined;
        const prevHeap = __isHeapVal(prevVal);
        const valHeap = __isHeapVal(val);
        if (!hadKey) {
          this._transactPersistWrite(undefined, val, 64, () => {
            obj[key] = val;
          });
          return;
        }
        // Existing key overwritten with non-nil value:
        if (prevVal === val) return;
        if (!prevHeap && !valHeap) {
          // R5-02/R5-05: Primitive-to-primitive overwrite on existing key (`self.i = self.i + 1`)
          // changes zero reachable bytes — no persistent mutation or heap scan needed!
          obj[key] = val;
          return;
        }
        this._transactPersistWrite(
          prevVal,
          val,
          0,
          () => {
            obj[key] = val;
          },
          { kind: "prop", obj, key: String(key) },
        );
      };
      const concatFn = (a, b) => this._allocTempString(String(__first(a)) + String(__first(b)));
      const exported = fn(env, __mret, __first, __unpackMret, __truthy, __len, allocTbl, tickFn, enterFn, exitFn, setFn, concatFn, regRootFn, __bindEnv, rebindFn, __cell, setCellFn) || {};
      const rootsToPromote = [exported];
      for (let i = 0; i < rootGetters.length; i++) {
        try {
          rootsToPromote.push(rootGetters[i]());
        } catch (_) {}
      }
      this._transactPersistBatch(rootsToPromote, () => {
        this.loadedModules.set(name, exported);
        this.moduleRoots.set(name, rootGetters);
      });
      return exported;
    } catch (err) {
      logs.push({ level: "error", source: name, message: `Luau web compile/load error: ${err?.message || err}` });
      return null;
    }
  }

  stepJson(jsonStr) {
    const req = JSON.parse(jsonStr);
    const logs = [];
    const commands = [];
    const sourceTag = { value: "luau" };
    const keysDown = new Set((req.keys_pressed || []).map((k) => String(k).toLowerCase()));
    const keysJust = new Set((req.keys_just_pressed || []).map((k) => String(k).toLowerCase()));
    const snap = req.snapshot || {};
    const keysReleased = new Set((snap.keys_just_released || []).map((k) => String(k).toLowerCase()));
    const clicked = new Set(snap.clicked_ui_nodes || []);
    const inputMap = snap.input_actions || {};
    const entitiesById = new Map((req.entities || []).map((e) => [Number(e.id), e]));
    const destroyedThisStep = new Set();
    // M07: Prune state belonging to entities removed/despawned from the world (safe for ID reuse).
    let prunedAnyEntity = false;
    for (const prevId of Array.from(this.initializedEntities)) {
      if (!entitiesById.has(Number(prevId))) {
        this.initializedEntities.delete(prevId);
        this.entityStates.delete(prevId);
        prunedAnyEntity = true;
      }
    }
    this._stepPendingDelta = 0;
    this._stepReconciles = 0;
    this._stepFutileShrinks = 0;
    let stepMutated = false;
    if (req.extra && req.extra.limits) {
      this.setLimits(req.extra.limits);
    }
    if (req.extra && Array.isArray(req.extra.contact_layers)) {
      this.contactLayers = req.extra.contact_layers;
      this.contactMatrixVersion = Number(req.extra.contact_matrix_version ?? this.contactMatrixVersion);
    }
    const parseOptVec3Strict = (v) => {
      if (v === undefined || v === null) return { ok: true, val: null };
      if (typeof v !== "object") return { ok: false, val: null };
      let x, y, z;
      if (Array.isArray(v)) {
        if (v.length !== 3) return { ok: false, val: null };
        x = Number(v[0]); y = Number(v[1]); z = Number(v[2]);
      } else if (v.x !== undefined || v.y !== undefined || v.z !== undefined) {
        if (v.x === undefined || v.y === undefined || v.z === undefined) return { ok: false, val: null };
        x = Number(v.x); y = Number(v.y); z = Number(v.z);
      } else {
        if (v[1] === undefined || v[2] === undefined || v[3] === undefined) return { ok: false, val: null };
        x = Number(v[1]); y = Number(v[2]); z = Number(v[3]);
      }
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        return { ok: false, val: null };
      }
      return { ok: true, val: [x, y, z] };
    };
    const parseReqVec3Strict = (v) => {
      if (v === undefined || v === null) return { ok: false, val: null };
      return parseOptVec3Strict(v);
    };
    const parsePoseModeStrict = (mode, defaultMode = "replace") => {
      if (mode === undefined || mode === null) return defaultMode;
      if (typeof mode !== "string") return null;
      const s = mode.trim().toLowerCase();
      if (s === "replace" || s === "override") return "replace";
      if (s === "additive" || s === "add") return "additive";
      return null;
    };
    const parseOptWeightStrict = (w) => {
      if (w === undefined || w === null) return { ok: true, val: 1.0 };
      if (typeof w !== "number" || !Number.isFinite(w)) return { ok: false, val: 1.0 };
      return { ok: true, val: Math.max(0, Math.min(1, w)) };
    };
    const resolveBoneDto = (eid, boneName) => {
      const ent = entitiesById.get(Number(eid));
      if (!ent || !Array.isArray(ent.skeleton_bones)) return null;
      const target = String(boneName || "");
      const exact = ent.skeleton_bones.find((b) => b.name === target);
      if (exact) return exact;
      const lower = target.toLowerCase();
      return ent.skeleton_bones.find((b) => String(b.name || "").toLowerCase() === lower) || null;
    };
    const resolveSurfaceAt = (pos, eid) => {
      const p = pos ? __toVec3(pos) : [0, 0, 0];
      if (typeof globalThis.__splaxResolveSurface === "function") {
        try {
          const res = globalThis.__splaxResolveSurface([
            p[0], p[1], p[2],
            eid !== undefined && eid !== null ? Number(eid) : undefined,
          ]);
          if (typeof res === "string" && res.length > 0) return res;
        } catch (_) {}
      }
      if (eid !== undefined && eid !== null) {
        const ent = entitiesById.get(Number(eid));
        if (ent && typeof ent.surface_material === "string" && ent.surface_material.length > 0) {
          return ent.surface_material;
        }
      }
      return "stone";
    };
    const effectiveContactLayers = () => {
      const sorted = (this.contactLayers || []).slice().sort((a, b) => Number(a?.priority ?? 0) - Number(b?.priority ?? 0));
      let startIdx = 0;
      for (let i = sorted.length - 1; i >= 0; i--) {
        const mm = String(sorted[i]?.asset?.merge_mode || "overlay").toLowerCase();
        if (mm === "replace") {
          startIdx = i;
          break;
        }
      }
      return sorted.slice(startIdx);
    };
    const buildSurfaceAncestors = (tag, layers) => {
      const parents = new Map();
      for (const layer of layers) {
        const sp = layer?.asset?.surface_parents || {};
        for (const [k, v] of Object.entries(sp)) {
          parents.set(String(k).toLowerCase(), String(v).toLowerCase());
        }
      }
      const chain = [];
      const seen = new Set();
      let cur = String(tag || "stone").trim().toLowerCase() || "stone";
      for (let hop = 0; hop < 16 && cur && !seen.has(cur); hop++) {
        seen.add(cur);
        chain.push(cur);
        if (parents.has(cur)) {
          cur = parents.get(cur);
        } else {
          const dot = cur.lastIndexOf(".");
          if (dot > 0) cur = cur.slice(0, dot);
          else break;
        }
      }
      return chain;
    };
    const ancestorDist = (surface, rulePattern, layers) => {
      const pat = String(rulePattern || "").trim().toLowerCase();
      if (pat === "*") return 0;
      const chain = buildSurfaceAncestors(surface, layers);
      const idx = chain.indexOf(pat);
      return idx >= 0 ? idx : -1;
    };
    const evalCurve1D = (curve, x) => {
      const keys = Array.isArray(curve?.keys) ? curve.keys : null;
      if (!keys || keys.length === 0) return x;
      const cx = Number.isFinite(x) ? x : 0;
      const clampOut = (val) => {
        let v = Number.isFinite(val) ? val : 0;
        if (typeof curve.clamp_min === "number" && Number.isFinite(curve.clamp_min)) v = Math.max(curve.clamp_min, v);
        if (typeof curve.clamp_max === "number" && Number.isFinite(curve.clamp_max)) v = Math.min(curve.clamp_max, v);
        return v;
      };
      const kTime = (k) => Number(k?.time ?? k?.t ?? 0);
      const kVal = (k) => Number(k?.value ?? 0);
      if (keys.length === 1 || cx <= kTime(keys[0])) return clampOut(kVal(keys[0]));
      const last = keys[keys.length - 1];
      if (cx >= kTime(last)) return clampOut(kVal(last));
      for (let i = 1; i < keys.length; i++) {
        const k0 = keys[i - 1];
        const k1 = keys[i];
        const t0 = kTime(k0);
        const t1 = kTime(k1);
        if (cx <= t1) {
          const dt = Math.max(1e-6, t1 - t0);
          const u = Math.max(0, Math.min(1, (cx - t0) / dt));
          const v0 = kVal(k0);
          const v1 = kVal(k1);
          const interp = String(k0?.interp ?? "linear").toLowerCase();
          if (interp === "step") return clampOut(u >= 1 ? v1 : v0);
          if (interp === "ease_in") return clampOut(v0 + (v1 - v0) * (u * u));
          if (interp === "ease_out") {
            const e = 1 - (1 - u) * (1 - u);
            return clampOut(v0 + (v1 - v0) * e);
          }
          if (interp === "ease_in_out") {
            const e = u * u * (3 - 2 * u);
            return clampOut(v0 + (v1 - v0) * e);
          }
          if (interp === "hermite") {
            const u2 = u * u;
            const u3 = u2 * u;
            const h00 = 2 * u3 - 3 * u2 + 1;
            const h10 = u3 - 2 * u2 + u;
            const h01 = -2 * u3 + 3 * u2;
            const h11 = u3 - u2;
            const m0 = Number(k0?.out_tangent ?? 0) * dt;
            const m1 = Number(k1?.in_tangent ?? 0) * dt;
            return clampOut(h00 * v0 + h10 * m0 + h01 * v1 + h11 * m1);
          }
          return clampOut(v0 + (v1 - v0) * u);
        }
      }
      return clampOut(kVal(last));
    };
    const capitalizeSwitch = (s) => {
      const clean = String(s || "stone").trim();
      return clean ? clean[0].toUpperCase() + clean.slice(1) : "Stone";
    };
    const previewContactPlan = (opts, ownerId) => {
      const pos = opts && opts.pos ? __toVec3(opts.pos) : [0, 0, 0];
      const normal = opts && opts.normal ? __toVec3(opts.normal, [0, 1, 0]) : [0, 1, 0];
      const ea = opts?.entity_a !== undefined && opts?.entity_a !== null ? Number(opts.entity_a) : ownerId;
      const eb = opts?.entity_b !== undefined && opts?.entity_b !== null ? Number(opts.entity_b) : null;
      const saRaw = String(opts?.surface_a || "").trim().toLowerCase();
      const sbRaw = String(opts?.surface_b || "").trim().toLowerCase();
      const kind = String(opts?.kind || "impact").trim().toLowerCase();
      const impulse = Number.isFinite(Number(opts?.impulse)) ? Number(opts.impulse) : 5.0;
      const evTagsArr = __toSeqArray(opts?.tags).map((t) => String(t).trim().toLowerCase()).filter(Boolean);
      // M06: Prefer exact Rust `ContactMatrixRegistry::resolve` WASM callback when running in player-web!
      if (typeof globalThis.__splaxPreviewContact === "function") {
        try {
          const raw = globalThis.__splaxPreviewContact(JSON.stringify({
            pos,
            normal,
            surface_a: saRaw,
            surface_b: sbRaw,
            kind,
            impulse,
            entity_a: ea,
            entity_b: eb,
            tags: evTagsArr,
          }));
          if (typeof raw === "string" && raw.length > 0) {
            const resp = JSON.parse(raw);
            if (resp && resp.available) {
              if (!resp.plan) return undefined;
              const p = resp.plan;
              return __tbl([], [
                ["matched_layer", String(p.matched_layer || "")],
                ["matched_rule_index", Number(p.matched_rule_index || 0)],
                ["surface_a", String(p.surface_a || "")],
                ["surface_b", String(p.surface_b || "")],
                ["kind", String(p.kind || kind)],
                ["intensity", Number(p.intensity ?? 0)],
                ["vfx_recipe", p.vfx_recipe ?? undefined],
                ["audio_event", p.audio_event ?? undefined],
                ["surface_switch_group", String(p.surface_switch_group || "Surface")],
                ["surface_switch_state", String(p.surface_switch_state || "")],
                ["rumble", Array.isArray(p.rumble) ? __tbl(p.rumble) : undefined],
                ["gameplay_cue", p.gameplay_cue ?? undefined],
                ["has_contact_mark", Boolean(p.has_contact_mark)],
                ["custom_params", p.custom_params && Object.keys(p.custom_params).length > 0 ? { ...p.custom_params } : undefined],
                ["tags", Array.isArray(p.tags) && p.tags.length > 0 ? __tbl(p.tags) : undefined],
              ]);
            }
          }
        } catch (_) {}
      }
      const sa = saRaw || resolveSurfaceAt(pos, ea);
      const sb = sbRaw || resolveSurfaceAt(pos, eb);
      const evTags = new Set(evTagsArr);
      const layers = effectiveContactLayers();
      let best = null;
      for (const layer of layers) {
        const prio = Number(layer?.priority ?? 0);
        const layerId = String(layer?.id ?? "");
        const rules = layer?.asset?.rules || [];
        for (let ruleIndex = 0; ruleIndex < rules.length; ruleIndex++) {
          const rule = rules[ruleIndex];
          const rKind = typeof rule.kind === "string"
            ? rule.kind.toLowerCase()
            : (rule.kind?.custom ? String(rule.kind.custom).toLowerCase() : "");
          if (rKind !== kind) continue;
          if (impulse < Number(rule.min_impulse ?? 0)) continue;
          const reqTags = __toSeqArray(rule.required_tags).map((t) => String(t).trim().toLowerCase()).filter(Boolean);
          if (reqTags.length > 0 && !reqTags.every((t) => evTags.has(t))) continue;
          const tagSpec = reqTags.length;
          const tryPair = (ra, rb, swapped) => {
            const da = ra === "*" ? null : ancestorDist(sa, ra, layers);
            const db = rb === "*" ? null : ancestorDist(sb, rb, layers);
            if (da === -1 || db === -1) return;
            const tier = da !== null && db !== null ? 4 : (da !== null || db !== null ? 2 : 1);
            const invDist = 65535 - ((da || 0) + (db || 0));
            const dirBonus = rule.symmetric === false ? 1 : 0;
            const score = [tier, invDist, tagSpec, dirBonus, prio];
            const better = !best || score.some((v, i) => v !== best.score[i] && v > best.score[i] && score.slice(0, i).every((x, j) => x === best.score[j]));
            if (better) best = { score, rule, swapped, layerId, ruleIndex };
          };
          tryPair(rule.surface_a, rule.surface_b, false);
          if (rule.symmetric !== false) tryPair(rule.surface_b, rule.surface_a, true);
        }
      }
      if (!best || best.rule.suppress) return undefined;
      const r = best.rule;
      const minImp = Number(r.min_impulse ?? 0);
      const denom = Math.max(Number(r.max_impulse ?? 10) - minImp, 0.1);
      const rawT = Math.max(0, Math.min(1, (impulse - minImp) / denom));
      const intensity = Math.max(0.1, Math.min(2.0, evalCurve1D(r.intensity_curve, rawT)));
      const scaledRumble = Array.isArray(r.rumble) && r.rumble.length >= 3
        ? __tbl([
            Math.max(0, Math.min(1, Number(r.rumble[0]) * intensity)),
            Math.max(0, Math.min(1, Number(r.rumble[1]) * intensity)),
            Math.max(0.02, Math.min(1.5, Number(r.rumble[2]))),
          ])
        : undefined;
      return __tbl([], [
        ["matched_layer", String(best.layerId || "")],
        ["matched_rule_index", Number(best.ruleIndex || 0)],
        ["surface_a", sa],
        ["surface_b", sb],
        ["kind", kind],
        ["intensity", intensity],
        ["vfx_recipe", r.vfx_recipe ?? undefined],
        ["audio_event", r.audio_event ?? undefined],
        ["surface_switch_group", r.surface_switch_group ?? "Surface"],
        ["surface_switch_state", capitalizeSwitch(sb)],
        ["rumble", scaledRumble],
        ["gameplay_cue", r.gameplay_cue ?? undefined],
        ["has_contact_mark", Boolean(r.contact_mark)],
        ["custom_params", r.custom_params ? __tbl([], Object.entries(r.custom_params)) : undefined],
        ["tags", Array.isArray(r.tags) ? __tbl(r.tags) : undefined],
      ]);
    };
    const actionDown = (act) => {
      const binds = inputMap[act] || defaultActionKeys(act);
      return binds.some((k) => keysDown.has(String(k).toLowerCase()));
    };
    const actionJust = (act) => {
      const binds = inputMap[act] || defaultActionKeys(act);
      return binds.some((k) => keysJust.has(String(k).toLowerCase()));
    };
    const mousePos = Array.isArray(snap.mouse_pos) ? snap.mouse_pos : [0, 0];
    const mouseDelta = Array.isArray(snap.mouse_delta) ? snap.mouse_delta : [0, 0];
    const mouseWheel = Number(snap.mouse_wheel ?? 0);
    const mousePressed = Array.isArray(snap.mouse_pressed) ? snap.mouse_pressed : [false, false, false];
    const mouseJust = Array.isArray(snap.mouse_just_pressed) ? snap.mouse_just_pressed : [false, false, false];
    let cursorLocked = Boolean(snap.cursor_locked);
    const parseMouseBtn = (btn) => {
      if (typeof btn === "number") return btn >= 0 && btn <= 2 ? Math.trunc(btn) : null;
      const s = String(btn || "").trim().toLowerCase();
      if (s === "left" || s === "lmb" || s === "mouse_left" || s === "0") return 0;
      if (s === "right" || s === "rmb" || s === "mouse_right" || s === "1") return 1;
      if (s === "middle" || s === "mmb" || s === "mouse_middle" || s === "2") return 2;
      return null;
    };
    const collectExcluded = (opts) => {
      const ex = new Set();
      if (!opts || typeof opts !== "object") return ex;
      const stack = [];
      const addList = (tbl, fn) => {
        if (!tbl || typeof tbl !== "object") return;
        const n = __len(tbl);
        for (let i = 1; i <= n; i++) fn(tbl[i]);
      };
      addList(opts.ignore_entities, (id) => ex.add(Number(id)));
      addList(opts.ignore_subtrees, (id) => stack.push(Number(id)));
      const ignoreTags = new Set();
      addList(opts.ignore_tags, (t) => ignoreTags.add(String(t)));
      if (ignoreTags.size > 0) {
        for (const e of req.entities || []) {
          if (Array.isArray(e.tags) && e.tags.some((t) => ignoreTags.has(String(t)))) {
            stack.push(Number(e.id));
          }
        }
      }
      while (stack.length > 0) {
        const cur = stack.pop();
        if (ex.has(cur)) continue;
        ex.add(cur);
        const ent = entitiesById.get(cur);
        if (ent && Array.isArray(ent.children)) {
          for (const c of ent.children) stack.push(Number(c));
        }
      }
      return ex;
    };
    const castWorld = (origin, dir, maxDist, radius, opts) => {
      const o = __toVec3(origin);
      const dRaw = __toVec3(dir, [0, 0, -1]);
      const dLen = Math.hypot(dRaw[0], dRaw[1], dRaw[2]);
      if (dLen < 1e-6) return undefined;
      const d = [dRaw[0] / dLen, dRaw[1] / dLen, dRaw[2] / dLen];
      const maxD = Math.max(0.01, Math.min(500, Number(maxDist ?? 100)));
      const r = Math.max(0, Math.min(2, Number(radius ?? 0)));
      // M05: Prefer exact Native-parity WASM `WorldSpatialCache` SDF/Terrain/subtree/tag solver!
      if (typeof globalThis.__splaxSpatialCast === "function") {
        const filter = {
          ignore_entities: __toSeqArray(opts?.ignore_entities).map(Number).filter(Number.isFinite),
          ignore_subtrees: __toSeqArray(opts?.ignore_subtrees).map(Number).filter(Number.isFinite),
          ignore_tags: __toSeqArray(opts?.ignore_tags).map(String),
        };
        try {
          const raw = globalThis.__splaxSpatialCast([
            o[0], o[1], o[2], d[0], d[1], d[2], maxD, r, JSON.stringify(filter),
          ]);
          if (typeof raw === "string" && raw.length > 0) {
            const parsed = JSON.parse(raw);
            // Support both structured `{ available: true, hit: ... }` and legacy flat hit DTO
            const isEnvelope = parsed && typeof parsed === "object" && "available" in parsed;
            if (isEnvelope) {
              if (!parsed.available) {
                // Fall through to proxy only when snapshot was not available
              } else {
                const hit = parsed.hit;
                if (!hit) return undefined;
                return __tbl([], [
                  ["entity", hit.entity ?? undefined],
                  ["pos", __vecToLua(hit.pos || [0, 0, 0])],
                  ["normal", __vecToLua(hit.normal || [0, 1, 0])],
                  ["distance", Number(hit.distance ?? 0)],
                ]);
              }
            } else {
              return __tbl([], [
                ["entity", parsed.entity ?? undefined],
                ["pos", __vecToLua(parsed.pos || [0, 0, 0])],
                ["normal", __vecToLua(parsed.normal || [0, 1, 0])],
                ["distance", Number(parsed.distance ?? 0)],
              ]);
            }
          }
        } catch (e) {
          logs.push({ level: "warn", source: sourceTag.value, message: `spatial_cast: ${e?.message || e}` });
          return undefined;
        }
      }
      const ex = collectExcluded(opts);
      let bestT = maxD;
      let best = undefined;
      for (const ent of req.entities || []) {
        if (ent.active === false) continue;
        const id = Number(ent.id);
        if (ex.has(id) || destroyedThisStep.has(id)) continue;
        const p = ent.pos || [0, 0, 0];
        const sc = ent.scale || [1, 1, 1];
        const rad = 0.65 * Math.max(Math.abs(sc[0]), Math.abs(sc[1]), Math.abs(sc[2]), 0.15) + r;
        const ocx = o[0] - p[0], ocy = o[1] - p[1], ocz = o[2] - p[2];
        const bDot = ocx * d[0] + ocy * d[1] + ocz * d[2];
        const cVal = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
        const disc = bDot * bDot - cVal;
        if (disc >= 0) {
          const t = -bDot - Math.sqrt(disc);
          if (t > 0.01 && t < bestT) {
            const hx = o[0] + d[0] * t, hy = o[1] + d[1] * t, hz = o[2] + d[2] * t;
            let nx = hx - p[0], ny = hy - p[1], nz = hz - p[2];
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            bestT = t;
            best = __tbl([], [
              ["entity", id],
              ["pos", __vecToLua([hx - nx * r, hy - ny * r, hz - nz * r])],
              ["normal", __vecToLua([nx, ny, nz])],
              ["distance", t],
            ]);
          }
        }
      }
      return best;
    };

    const makeCtx = (ownerId, sourceName, persistentBus, paramsObj, selfObj) => ({
      owner: ownerId,
      dt: req.dt || 0,
      sim_time: req.sim_time || 0,
      params: paramsObj || {},
      self_state: selfObj || {},
      game_state: this.gameState,
      log: (msg) => logs.push({ level: "info", source: sourceName, message: String(msg) }),
      warn: (msg) => logs.push({ level: "warn", source: sourceName, message: String(msg) }),
      error: (msg) => logs.push({ level: "error", source: sourceName, message: String(msg) }),
      world: {
        get_pos: (eid) => {
          const ent = entitiesById.get(Number(eid));
          return ent ? __vecToLua(ent.pos) : undefined;
        },
        get_rot: (eid) => {
          const ent = entitiesById.get(Number(eid));
          return ent ? __vecToLua(ent.rot_deg) : undefined;
        },
        get_scale: (eid) => {
          const ent = entitiesById.get(Number(eid));
          return ent ? __vecToLua(ent.scale) : undefined;
        },
        translate: (eid, delta) =>
          commands.push({ op: "translate", source: sourceName, entity: Number(eid), delta: __toVec3(delta) }),
        set_pos: (eid, pos) =>
          commands.push({ op: "set_pos", source: sourceName, entity: Number(eid), pos: __toVec3(pos) }),
        set_rot: (eid, rot) =>
          commands.push({ op: "set_rot", source: sourceName, entity: Number(eid), rot_deg: __toVec3(rot) }),
        set_scale: (eid, sc) =>
          commands.push({ op: "set_scale", source: sourceName, entity: Number(eid), scale: __toVec3(sc, [1, 1, 1]) }),
        set_group_active: (tag, active) =>
          commands.push({ op: "set_group_active", source: sourceName, tag: String(tag), active: Boolean(active) }),
        find_by_name: (name) => {
          const ent = (req.entities || []).find((e) => e.name === String(name));
          return ent ? Number(ent.id) : undefined;
        },
        find_by_tag: (tag) => {
          const ids = (req.entities || []).filter((e) => Array.isArray(e.tags) && e.tags.includes(String(tag))).map((e) => Number(e.id));
          return __tbl(ids);
        },
        raycast: (origin, dir, maxDist, opts) => castWorld(origin, dir, maxDist, 0, opts),
        sphere_cast: (origin, dir, maxDist, radius, opts) => castWorld(origin, dir, maxDist, radius, opts),
        probe_spring_arm: (origin, dir, maxDist, probeRadius, opts) => {
          if (typeof globalThis.__splaxProbeSpringArm !== "function") return undefined;
          const o = __toVec3(origin);
          const d = __toVec3(dir, [0, 0, -1]);
          const mask = opts && opts.collision_mask !== undefined ? (Number(opts.collision_mask) >>> 0) : 0xFFFFFFFF;
          const ignoreList = [];
          if (opts && opts.ignore_entities) {
            const n = __len(opts.ignore_entities);
            if (n > 0) for (let i = 1; i <= n; i++) ignoreList.push(Number(opts.ignore_entities[i]));
            else if (Array.isArray(opts.ignore_entities)) for (const x of opts.ignore_entities) ignoreList.push(Number(x));
          } else if (opts && opts.ignore_entity !== undefined) {
            ignoreList.push(Number(opts.ignore_entity));
          }
          try {
            const res = globalThis.__splaxProbeSpringArm([
              o[0], o[1], o[2], d[0], d[1], d[2],
              Number(maxDist ?? 10), Number(probeRadius ?? 0.22),
              mask, JSON.stringify(ignoreList),
            ]);
            return typeof res === "number" && Number.isFinite(res) ? res : undefined;
          } catch (e) {
            logs.push({ level: "warn", source: sourceName, message: `probe_spring_arm: ${e?.message || e}` });
            return undefined;
          }
        },
        destroy: (eid) => {
          const numId = Number(eid);
          if (!destroyedThisStep.has(numId)) {
            destroyedThisStep.add(numId);
            this.initializedEntities.delete(numId);
            this.entityStates.delete(numId);
            commands.push({ op: "destroy_entity", source: sourceName, entity: numId });
          }
        },
        spawn_prefab: (uri, opts) =>
          commands.push({
            op: "spawn_prefab",
            source: sourceName,
            uri: String(uri),
            pos: opts && opts.pos ? __toVec3(opts.pos) : null,
            name: opts && opts.name ? String(opts.name) : null,
          }),
      },
      input: {
        is_pressed: (k) => keysDown.has(String(k).toLowerCase()),
        just_pressed: (k) => keysJust.has(String(k).toLowerCase()),
        just_released: (k) => keysReleased.has(String(k).toLowerCase()),
        is_key_down: (k) => keysDown.has(String(k).toLowerCase()),
        was_key_just_pressed: (k) => keysJust.has(String(k).toLowerCase()),
        action_pressed: actionDown,
        is_action_pressed: actionDown,
        action_just_pressed: actionJust,
        action_axis: (neg, pos) => (actionDown(pos) ? 1 : 0) - (actionDown(neg) ? 1 : 0),
        mouse_pos: () => __tbl(snap.mouse_pos || [0, 0]),
        mouse_delta: () => __tbl(snap.mouse_delta || [0, 0]),
        mouse_wheel: () => Number(snap.mouse_wheel || 0),
        mouse_pressed: (b) => {
          const i = parseMouseBtn(b);
          return i !== null && i >= 0 ? Boolean((snap.mouse_pressed || [])[i]) : false;
        },
        mouse_just_pressed: (b) => {
          const i = parseMouseBtn(b);
          return i !== null && i >= 0 ? Boolean((snap.mouse_just_pressed || [])[i]) : false;
        },
        set_cursor_locked: (locked) =>
          commands.push({ op: "set_cursor_locked", source: sourceName, locked: Boolean(locked) }),
        is_cursor_locked: () => Boolean(snap.cursor_locked),
        was_cursor_capture_clicked: () => Boolean(snap.cursor_capture_clicked),
        arm_cursor_capture_on_next_click: (armed) =>
          commands.push({ op: "arm_cursor_capture_on_next_click", source: sourceName, armed: Boolean(armed) }),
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
        on: (topic, fn) => {
          const entry = { topic: String(topic), fn, persistent: persistentBus };
          if (typeof fn === "function") {
            this._transactPersistWrite(undefined, fn, 0, () => {
              this.busListeners.push(entry);
              stepMutated = true;
            });
          } else {
            this.busListeners.push(entry);
          }
        },
        emit: (topic, payload) => {
          const p = payload || {};
          commands.push({ op: "bus_emit", topic: String(topic), payload: p });
          for (const l of this.busListeners) {
            if (l.topic === topic || l.topic === "*") {
              try {
                l.fn(p, makeCtx(0, "ctx.bus", l.persistent));
              } catch (e) {
                logs.push({ level: "error", source: "ctx.bus", message: String(e?.message || e) });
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
            pos: __toVec3(pos),
            normal: normal ? __toVec3(normal, [0, 1, 0]) : null,
          }),
      },
      wind: {
        add_impulse: (pos, dir, strength, radius) =>
          commands.push({
            op: "wind_impulse",
            pos: __toVec3(pos),
            dir: __toVec3(dir, [1, 0, 0]),
            strength: Number(strength ?? 10),
            radius: Number(radius ?? 3),
          }),
        set_guiding_target: (target) =>
          commands.push({ op: "wind_target", target: target ? __toVec3(target) : null }),
      },
      anim: {
        play: (a1, a2, a3) => {
          const eid = typeof a1 === "number" ? Number(a1) : Number(a3 ?? ownerId);
          const clip = typeof a1 === "number" ? String(a2) : String(a1);
          const loop = typeof a1 === "number" ? Boolean(a3 ?? true) : true;
          commands.push({ op: "anim_play", entity: eid, clip, looping: loop });
        },
        set_param: (a1, a2, a3) => {
          const eid = typeof a1 === "number" ? Number(a1) : Number(a3 ?? ownerId);
          const param = typeof a1 === "number" ? String(a2) : String(a1);
          const val = typeof a1 === "number" ? Number(a3) : Number(a2);
          commands.push({ op: "anim_set_param", entity: eid, param, value: val });
        },
        set_ik_target: (a1, a2, a3, a4, a5) => {
          const eid = typeof a1 === "number" ? Number(a1) : Number(a5 ?? ownerId);
          const ikName = typeof a1 === "number" ? String(a2) : String(a1);
          const posVal = typeof a1 === "number" ? a3 : a2;
          const weightVal = typeof a1 === "number" ? a4 : a3;
          const enabledVal = typeof a1 === "number" ? a5 : a4;
          const parsed = parseReqVec3Strict(posVal);
          if (!parsed.ok || !parsed.val) return;
          commands.push({
            op: "anim_set_ik_target",
            entity: eid,
            ik_name: ikName,
            target_world: parsed.val,
            weight: typeof weightVal === "number" && Number.isFinite(weightVal) ? weightVal : null,
            enabled: enabledVal !== undefined && enabledVal !== null ? Boolean(enabledVal) : null,
          });
        },
        set_aim_target: (eid, aimName, posVal, weightVal, enabledVal) => {
          const parsed = parseReqVec3Strict(posVal);
          if (!parsed.ok || !parsed.val) return;
          commands.push({
            op: "anim_set_aim_target",
            entity: Number(eid),
            aim_name: String(aimName),
            target_world: parsed.val,
            weight: typeof weightVal === "number" && Number.isFinite(weightVal) ? weightVal : null,
            enabled: enabledVal !== undefined && enabledVal !== null ? Boolean(enabledVal) : null,
          });
        },
        set_quantize_fps: (fpsOpt, entOpt) =>
          commands.push({
            op: "anim_set_quantize_fps",
            entity: entOpt !== undefined && entOpt !== null ? Number(entOpt) : ownerId,
            fps: fpsOpt !== undefined && fpsOpt !== null ? Number(fpsOpt) : null,
          }),
        squash_stretch: (scaleY, durOpt, entOpt) =>
          commands.push({
            op: "anim_squash_stretch",
            entity: entOpt !== undefined && entOpt !== null ? Number(entOpt) : ownerId,
            scale_y: Number(scaleY),
            duration: durOpt !== undefined && durOpt !== null ? Number(durOpt) : null,
          }),
        set_bone_pose: (eid, bone, poseTbl) => {
          if (!bone || !String(bone).trim() || !poseTbl || typeof poseTbl !== "object") return false;
          const pos = parseOptVec3Strict(poseTbl.pos);
          const rot = parseOptVec3Strict(poseTbl.rot_deg ?? poseTbl.rot);
          const scale = parseOptVec3Strict(poseTbl.scale);
          const mode = parsePoseModeStrict(poseTbl.mode, "replace");
          const w = parseOptWeightStrict(poseTbl.weight);
          if (!pos.ok || !rot.ok || !scale.ok || !mode || !w.ok) return false;
          commands.push({
            op: "anim_set_bone_pose",
            entity: Number(eid),
            bone: String(bone),
            pos: pos.val,
            rot_deg: rot.val,
            scale: scale.val,
            mode,
            weight: w.val,
          });
          return true;
        },
        set_pose_batch: (eid, posesTbl, defaultMode) => {
          if (!posesTbl || typeof posesTbl !== "object") return false;
          const defMode = parsePoseModeStrict(defaultMode, "replace");
          if (!defMode) return false;
          const entries = [];
          for (const [k, v] of Object.entries(posesTbl)) {
            if (entries.length >= 256) return false;
            if (!v || typeof v !== "object") return false;
            const bone = /^\d+$/.test(k) ? String(v.bone || "") : String(k);
            if (!bone.trim()) return false;
            const pos = parseOptVec3Strict(v.pos);
            const rot = parseOptVec3Strict(v.rot_deg ?? v.rot);
            const scale = parseOptVec3Strict(v.scale);
            const mode = parsePoseModeStrict(v.mode, defMode);
            const w = parseOptWeightStrict(v.weight);
            if (!pos.ok || !rot.ok || !scale.ok || !mode || !w.ok) return false;
            entries.push({
              bone,
              pos: pos.val,
              rot_deg: rot.val,
              scale: scale.val,
              mode,
              weight: w.val,
            });
          }
          if (entries.length > 0) {
            commands.push({ op: "anim_set_pose_batch", entity: Number(eid), entries });
          }
          return true;
        },
        clear_bone_pose: (eid, boneOpt) =>
          commands.push({
            op: "anim_clear_bone_pose",
            entity: Number(eid),
            bone: boneOpt ? String(boneOpt) : null,
          }),
        get_bone_pos: (eid, boneName) => {
          const b = resolveBoneDto(eid, boneName);
          return b ? __vecToLua(b.pos) : undefined;
        },
        get_bone_transform: (eid, boneName) => {
          const b = resolveBoneDto(eid, boneName);
          if (!b) return undefined;
          return __tbl([], [
            ["pos", __vecToLua(b.pos)],
            ["rot_deg", __vecToLua(b.rot_deg)],
            ["forward", __vecToLua(b.forward)],
            ["up", __vecToLua(b.up)],
          ]);
        },
        list_bones: (eid) => {
          const ent = entitiesById.get(Number(eid));
          const names = Array.isArray(ent?.skeleton_bones) ? ent.skeleton_bones.map((b) => b.name) : [];
          return __tbl(names);
        },
      },
      contact: {
        emit: (opts) => {
          if (!opts || typeof opts !== "object") return;
          const pos = opts.pos ? __toVec3(opts.pos) : [0, 0, 0];
          const normal = opts.normal ? __toVec3(opts.normal, [0, 1, 0]) : [0, 1, 0];
          commands.push({
            op: "contact_emit",
            event: {
              pos,
              normal,
              surface_a: String(opts.surface_a || ""),
              surface_b: String(opts.surface_b || ""),
              kind: String(opts.kind || "impact"),
              impulse: Number.isFinite(Number(opts.impulse)) ? Number(opts.impulse) : 5.0,
              entity_a: opts.entity_a !== undefined && opts.entity_a !== null ? Number(opts.entity_a) : ownerId,
              entity_b: opts.entity_b !== undefined && opts.entity_b !== null ? Number(opts.entity_b) : null,
              player_index: opts.player_index !== undefined && opts.player_index !== null ? Number(opts.player_index) : null,
              tangent: opts.tangent ? __toVec3(opts.tangent) : null,
              speed: opts.speed !== undefined && opts.speed !== null && Number.isFinite(Number(opts.speed)) ? Number(opts.speed) : null,
              tags: __toSeqArray(opts.tags).map(String),
            },
          });
        },
        resolve_surface: (pos, eid) => resolveSurfaceAt(pos, eid),
        preview: (opts) => previewContactPlan(opts, ownerId),
        mount_matrix: (layer, uriOrTbl, priority) => {
          const lStr = String(layer || "").trim();
          if (!lStr) return;
          if (__isReservedContactLayer(lStr)) {
            logs.push({ level: "warn", source: sourceName, message: `ctx.contact.mount_matrix('${lStr}') rejected: reserved persistent layer` });
            return;
          }
          const prio = priority !== undefined && priority !== null ? Number(priority) : null;
          if (typeof uriOrTbl === "string") {
            commands.push({ op: "contact_mount_matrix", layer: lStr, uri: uriOrTbl, priority: prio });
          } else if (uriOrTbl && typeof uriOrTbl === "object") {
            commands.push({ op: "contact_mount_matrix", layer: lStr, asset: __normalizeMatrixAssetDto(uriOrTbl), priority: prio });
          }
        },
        unmount_matrix: (layer) => {
          const lStr = String(layer || "").trim();
          if (!lStr) return;
          if (__isReservedContactLayer(lStr)) {
            logs.push({ level: "warn", source: sourceName, message: `ctx.contact.unmount_matrix('${lStr}') rejected: reserved persistent layer` });
            return;
          }
          commands.push({ op: "contact_unmount_matrix", layer: lStr });
        },
        set_rule: (layer, ruleTbl, priority) => {
          const lStr = String(layer || "").trim();
          if (!lStr || !ruleTbl || typeof ruleTbl !== "object") return;
          if (__isReservedContactLayer(lStr)) {
            logs.push({ level: "warn", source: sourceName, message: `ctx.contact.set_rule('${lStr}') rejected: reserved persistent layer` });
            return;
          }
          commands.push({
            op: "contact_set_rule",
            layer: lStr,
            rule: __normalizeRuleDto(ruleTbl),
            priority: priority !== undefined && priority !== null ? Number(priority) : null,
          });
        },
        set_surface_parent: (layer, child, parent, priority) => {
          const lStr = String(layer || "").trim();
          if (!lStr || !String(child || "").trim() || !String(parent || "").trim()) return;
          if (__isReservedContactLayer(lStr)) {
            logs.push({ level: "warn", source: sourceName, message: `ctx.contact.set_surface_parent('${lStr}') rejected: reserved persistent layer` });
            return;
          }
          commands.push({
            op: "contact_set_surface_parent",
            layer: lStr,
            child: String(child),
            parent: String(parent),
            priority: priority !== undefined && priority !== null ? Number(priority) : null,
          });
        },
      },
      camera: {
        get_pos: () => __vecToLua(snap.camera_eye || [0, 2, 6]),
        set_pose: (pos, rotOpt, entOpt) =>
          commands.push({
            op: "camera_set_pose",
            source: sourceName,
            entity: entOpt !== undefined && entOpt !== null ? Number(entOpt) : null,
            pos: __toVec3(pos),
            rot_deg: rotOpt ? __toVec3(rotOpt) : null,
          }),
        look_at: (target, entOpt) =>
          commands.push({
            op: "camera_look_at",
            source: sourceName,
            entity: entOpt !== undefined && entOpt !== null ? Number(entOpt) : null,
            target: __toVec3(target),
          }),
        set_fov: (fovDeg, entOpt) =>
          commands.push({
            op: "camera_set_fov",
            source: sourceName,
            entity: entOpt !== undefined && entOpt !== null ? Number(entOpt) : null,
            fov_deg: Number(fovDeg),
          }),
        get_basis_xz: () =>
          __tbl([], [
            ["forward", __tbl(snap.camera_forward_xz || [0, -1])],
            ["right", __tbl(snap.camera_right_xz || [1, 0])],
          ]),
        shake: (amplitude, duration, frequency) =>
          commands.push({
            op: "camera_shake",
            source: sourceName,
            amplitude: Number(amplitude),
            duration: Number(duration),
            frequency: frequency ? Number(frequency) : 24.0,
          }),
        set_virtual_pose: (eid, eye, target, fovDeg, rollDeg) =>
          commands.push({
            op: "camera_set_virtual_pose",
            entity: Number(eid),
            eye: __toVec3(eye),
            target: __toVec3(target),
            fov_y_deg: fovDeg !== undefined && fovDeg !== null ? Number(fovDeg) : null,
            roll_deg: rollDeg !== undefined && rollDeg !== null ? Number(rollDeg) : null,
          }),
        set_move_basis_yaw: (yawDeg) =>
          commands.push({
            op: "camera_set_move_basis_yaw",
            yaw_deg: yawDeg !== undefined && yawDeg !== null ? Number(yawDeg) : null,
          }),
      },
      debug: {
        draw_line: () => {},
        draw_ray: () => {},
        draw_arrow: () => {},
        draw_box: () => {},
        draw_sphere: () => {},
        draw_capsule: () => {},
        draw_axes: () => {},
        draw_text_3d: () => {},
        clear_draw: () => {},
      },
      scene: {
        load: (uri) => commands.push({ op: "load_scene", uri: String(uri) }),
        reload: () => commands.push({ op: "reload_scene" }),
      },
      sequence: {
        play: (eid) => commands.push({ op: "sequence_play", entity: Number(eid) }),
        stop: (eid) => commands.push({ op: "sequence_stop", entity: Number(eid) }),
      },
      render: {
        load_graph: (uri) => commands.push({ op: "render_load_graph", uri: String(uri) }),
        mount_graph: (uri) => commands.push({ op: "render_load_graph", uri: String(uri) }),
        unmount_graph: (name) => commands.push({ op: "render_unmount_graph", name: String(name) }),
        set_enabled: (name, enabled) => commands.push({ op: "render_set_enabled", name: String(name), enabled: Boolean(enabled) }),
        set_param: (graph, buffer, values) => {
          const vals = [];
          const n = __len(values);
          if (n > 0) for (let i = 1; i <= n; i++) vals.push(Number(values[i] ?? 0));
          else if (Array.isArray(values)) for (const x of values) vals.push(Number(x ?? 0));
          commands.push({ op: "render_set_param", graph: String(graph), buffer: String(buffer), values: vals });
        },
        apply_lighting_preset: (arg) => {
          const uri_or_json = typeof arg === "string" ? arg : JSON.stringify(arg ?? {});
          commands.push({ op: "render_apply_lighting_preset", uri_or_json });
        },
        set_lod_bias: (bias) => {
          const b = Number(bias);
          if (Number.isFinite(b)) commands.push({ op: "render_set_lod_bias", bias: b });
        },
        set_forced_lod: (level) => {
          const v = level == null ? null : Math.max(0, Math.min(6, Math.floor(Number(level))));
          commands.push({ op: "render_set_forced_lod", level: Number.isFinite(v) ? v : null });
        },
        set_hlod_enabled: (enabled) => {
          commands.push({ op: "render_set_hlod_enabled", enabled: Boolean(enabled) });
        },
      },
      texture: {
        create: (name, w, h, fmt = "rgba8_srgb") =>
          commands.push({ op: "texture_create", name: String(name), width: Number(w), height: Number(h), format: String(fmt) }),
        load_uri: (name, uri) =>
          commands.push({ op: "texture_load_uri", name: String(name), uri: String(uri) }),
        draw_text_grid: (name, cols, rows, lines, fg, bg) => {
          const isStr = typeof lines === "string";
          const arr = [];
          if (!isStr) {
            const n = __len(lines);
            for (let i = 1; i <= n; i++) arr.push(String(lines[i] ?? ""));
          }
          commands.push({
            op: "texture_draw_text_grid",
            name: String(name),
            cols: Number(cols),
            rows: Number(rows),
            text: isStr ? lines : "",
            lines: arr,
            fg: fg ? [fg[1] ?? 0, fg[2] ?? 255, fg[3] ?? 120, fg[4] ?? 255] : [120, 255, 160, 255],
            bg: bg ? [bg[1] ?? 0, bg[2] ?? 0, bg[3] ?? 0, bg[4] ?? 255] : [8, 16, 12, 255],
          });
        },
      },
      splat: {
        update_range: (eid, offset, pts) => {
          const arr = [];
          const n = __len(pts);
          for (let i = 1; i <= n; i++) {
            const p = pts[i];
            if (!p) continue;
            arr.push({
              pos: p.pos ? [Number(p.pos[1] ?? 0), Number(p.pos[2] ?? 0), Number(p.pos[3] ?? 0)] : [0, 0, 0],
              scale: p.scale ? [Number(p.scale[1] ?? 0.06), Number(p.scale[2] ?? 0.06), Number(p.scale[3] ?? 0.06)] : [0.06, 0.06, 0.06],
              rot: p.rot ? [Number(p.rot[1] ?? 0), Number(p.rot[2] ?? 0), Number(p.rot[3] ?? 0), Number(p.rot[4] ?? 1)] : undefined,
              normal: p.normal ? [Number(p.normal[1] ?? 0), Number(p.normal[2] ?? 1), Number(p.normal[3] ?? 0)] : [0, 1, 0],
              color: p.color ? [Number(p.color[1] ?? 255), Number(p.color[2] ?? 255), Number(p.color[3] ?? 255)] : [255, 255, 255],
              opacity: p.opacity !== undefined ? Number(p.opacity) : 1.0,
              footprint: p.footprint !== undefined ? Number(p.footprint) : undefined,
              outline_group_id: p.outline_group_id !== undefined ? Number(p.outline_group_id) : undefined,
              ramp_id: p.ramp_id !== undefined ? Number(p.ramp_id) : undefined,
              mat_slot: p.mat_slot !== undefined ? Number(p.mat_slot) : undefined,
            });
          }
          commands.push({ op: "splat_update_range", entity: Number(eid), offset: Number(offset || 0), splats: arr });
        },
        set_active_count: (eid, count) => {
          commands.push({ op: "splat_set_active_count", entity: Number(eid), count: Math.max(0, Number(count || 0)) });
        },
      },
    });

    // F05: Recursively convert incoming JSON values (payloads, tags, vectors) into 1-based Luau tables
    // so `p.tags[1]`, `p.pos[1]`, etc. match Native `mlua::LuaSerdeExt::to_value` verbatim!
    const jsToLuaValue = (v) => {
      if (v === null || v === undefined) return undefined;
      if (Array.isArray(v)) {
        return __tbl(v.map((el) => jsToLuaValue(el)));
      }
      if (typeof v === "object") {
        const kv = [];
        for (const [k, val] of Object.entries(v)) {
          const conv = jsToLuaValue(val);
          if (conv !== undefined) kv.push([k, conv]);
        }
        return __tbl([], kv);
      }
      return v;
    };

    // R3-05 / R4-03: Fast-path cached module lookup; cold-load defers full-heap scan to `finishStep()`
    // so loading 512 distinct modules in one step performs 1 unified scan instead of 513!
    const getMod = (modName) => {
      const cached = this.loadedModules.get(modName);
      if (cached) return cached;
      this._beginBudget(this._stepPendingDelta);
      const loaded = this._compileModule(modName, logs, sourceTag);
      if (loaded) {
        this._hookMutated = true;
        stepMutated = true;
      }
      this._endBudget(false);
      return loaded;
    };

    const finishStep = () => {
      if (stepMutated || prunedAnyEntity || this._heapMayShrink) {
        this.liveHeapBytes = this._measureReachableHeap(this.memoryLimitBytes + 1);
        this._heapMayShrink = false;
      }
      this._stepPendingDelta = 0;
      this._stepReconciles = 0;
      this._stepFutileShrinks = 0;
      return JSON.stringify({ logs, commands });
    };

    // Invoke a hook with `(ctx, self, ...extra)` (on_ready, on_physics_tick, on_frame, on_late_frame, on_scene_loaded)
    const invokeHook = (mod, ctx, selfTbl, fnName, extraArgs) => {
      if (!mod || typeof mod[fnName] !== "function") return;
      this._beginBudget(this._stepPendingDelta);
      let threw = false;
      try {
        mod[fnName](ctx, selfTbl, ...(extraArgs || []));
      } catch (err) {
        threw = true;
        logs.push({ level: "error", source: sourceTag.value, message: `${fnName}: ${err?.message || err}` });
      } finally {
        if (this._hookMutated) stepMutated = true;
        this._endBudget(threw);
      }
    };

    // Invoke a direct-signature Native callback `(ctx, ...args)` WITHOUT inserting `self`
    // (matches `vm.rs` for `on_event`, `on_cue`, `on_trigger_enter`, `on_trigger_stay`, `on_trigger_exit`!)
    const invokeDirectHook = (mod, ctx, fnName, args) => {
      if (!mod || typeof mod[fnName] !== "function") return;
      this._beginBudget(this._stepPendingDelta);
      let threw = false;
      try {
        mod[fnName](ctx, ...(args || []));
      } catch (err) {
        threw = true;
        logs.push({ level: "error", source: sourceTag.value, message: `${fnName}: ${err?.message || err}` });
      } finally {
        if (this._hookMutated) stepMutated = true;
        this._endBudget(threw);
      }
    };

    const gameplayEvents = Array.isArray(req.extra?.gameplay_events) ? req.extra.gameplay_events : [];

    // N03: Exact Native `on_cue(ctx, cue)` protocol: `ctx.owner = cue.source_entity`, `ctx.target = cue.target_entity`,
    // verbatim `GameplayCueEvent` fields (`cue_tag`, `op`, `source_entity`, `target_entity`, ...), NO `self` inserted!
    if (req.phase === "gameplay_cue") {
      const cue = req.extra?.cue;
      if (cue && typeof cue === "object") {
        const normCue = {
          cue_tag: cue.cue_tag ?? cue.tag ?? "",
          op: cue.op ?? "executed",
          source_entity: Number(cue.source_entity ?? cue.instigator ?? 0),
          target_entity: Number(cue.target_entity ?? cue.target ?? 0),
          magnitude: Number(cue.magnitude ?? 0),
          position: cue.position ? __vecToLua(cue.position) : undefined,
          normal: cue.normal ? __vecToLua(cue.normal) : undefined,
          payload: jsToLuaValue(cue.payload),
        };
        for (const modName of req.extra?.cue_handlers || []) {
          sourceTag.value = modName;
          const mod = getMod(modName);
          if (!mod) continue;
          const st = this.autoloadStates.get(modName) || {};
          const ctx = makeCtx(normCue.source_entity, modName, true, {}, st);
          ctx.target = normCue.target_entity;
          invokeDirectHook(mod, ctx, "on_cue", [normCue]);
        }
      }
      return finishStep();
    }

    // N03: Exact Native dual-sided `on_trigger_enter/stay/exit(ctx, counterparty_id, trigger_id[, stay_dt])` protocol!
    if (req.phase === "trigger_events") {
      for (const tev of req.extra?.trigger_events || []) {
        const triggerId = Number(tev.trigger_entity ?? tev.trigger_id ?? 0);
        const otherId = Number(tev.other_entity ?? tev.other_id ?? 0);
        const kind = String(tev.kind || "stay").toLowerCase();
        const hookName = kind === "enter" ? "on_trigger_enter" : kind === "exit" ? "on_trigger_exit" : "on_trigger_stay";
        const allowInactive = kind === "exit";
        const sides = [[triggerId, otherId, otherId]];
        if (otherId !== triggerId) {
          sides.push([otherId, triggerId, triggerId]);
        }
        for (const [ownerId, targetId, counterpartyId] of sides) {
          const ent = entitiesById.get(ownerId);
          if (!ent || destroyedThisStep.has(ownerId)) continue;
          if (!allowInactive && ent.active === false) continue;
          if (!ent.script_path || !this.modules.has(ent.script_path)) continue;
          sourceTag.value = ent.script_path;
          const mod = getMod(ent.script_path);
          if (!mod) continue;
          const paramsObj = ent.params && typeof ent.params === "object" ? ent.params : {};
          if (ent.active !== false && !this.initializedEntities.has(ent.id)) {
            this.initializedEntities.add(ent.id);
            const st = { id: Number(ent.id), name: ent.name || "" };
            Object.assign(st, paramsObj);
            this.entityStates.set(ent.id, st);
            stepMutated = true;
            const readyCtx = makeCtx(ownerId, ent.script_path, false, paramsObj, st);
            invokeHook(mod, readyCtx, st, "on_ready", []);
            if (destroyedThisStep.has(ownerId)) continue;
          }
          const st = this.entityStates.get(ent.id) || { id: ownerId, name: ent.name || "" };
          const ctx = makeCtx(ownerId, ent.script_path, false, paramsObj, st);
          ctx.target = targetId;
          const args = kind === "stay"
            ? [counterpartyId, triggerId, Number(tev.dt ?? req.dt ?? 0)]
            : [counterpartyId, triggerId];
          invokeDirectHook(mod, ctx, hookName, args);
        }
      }
      return finishStep();
    }

    // H04: Exact Native targeted `on_event(ctx, tag, magnitude, payload)` dispatch (ONLY to active `ev.target` entity!)
    if (req.phase === "physics_tick" && gameplayEvents.length > 0) {
      for (const gev of gameplayEvents) {
        const targetId = Number(gev.target ?? 0);
        const ent = entitiesById.get(targetId);
        if (!ent || ent.active === false || destroyedThisStep.has(targetId)) continue;
        if (!ent.script_path || !this.modules.has(ent.script_path)) continue;
        sourceTag.value = ent.script_path;
        const mod = getMod(ent.script_path);
        if (!mod) continue;
        const paramsObj = ent.params && typeof ent.params === "object" ? ent.params : {};
        if (!this.initializedEntities.has(ent.id)) {
          this.initializedEntities.add(ent.id);
          const st = { id: targetId, name: ent.name || "" };
          Object.assign(st, paramsObj);
          this.entityStates.set(ent.id, st);
          stepMutated = true;
          const readyCtx = makeCtx(targetId, ent.script_path, false, paramsObj, st);
          invokeHook(mod, readyCtx, st, "on_ready", []);
          if (destroyedThisStep.has(targetId)) continue;
        }
        const st = this.entityStates.get(ent.id) || { id: targetId, name: ent.name || "" };
        const ctx = makeCtx(targetId, ent.script_path, false, paramsObj, st);
        const payloadArg = jsToLuaValue(gev.payload);
        invokeDirectHook(mod, ctx, "on_event", [String(gev.tag || ""), Number(gev.magnitude ?? 0), payloadArg]);
      }
    }

    for (const modName of req.autoloads || []) {
      sourceTag.value = modName;
      const mod = getMod(modName);
      if (!mod) continue;
      if (!this.initializedAutoloads.has(modName)) {
        this.initializedAutoloads.add(modName);
        const st = {};
        this.autoloadStates.set(modName, st);
        stepMutated = true;
        const ctx = makeCtx(0, modName, true, {}, st);
        invokeHook(mod, ctx, st, "on_ready", []);
      }
      const st = this.autoloadStates.get(modName) || {};
      const ctx = makeCtx(0, modName, true, {}, st);
      if (req.phase === "physics_tick") {
        invokeHook(mod, ctx, st, "on_physics_tick", [req.dt || 0]);
      } else if (req.phase === "late_frame") {
        invokeHook(mod, ctx, st, "on_late_frame", [req.dt || 0]);
      } else if (req.phase === "scene_loaded") {
        invokeHook(mod, ctx, st, "on_scene_loaded", [req.extra?.scene_uri || ""]);
      }
    }

    for (const ent of req.entities || []) {
      if (ent.active === false || destroyedThisStep.has(Number(ent.id))) continue;
      if (!ent.script_path || !this.modules.has(ent.script_path)) continue;
      sourceTag.value = ent.script_path;
      const mod = getMod(ent.script_path);
      if (!mod) continue;
      const paramsObj = ent.params && typeof ent.params === "object" ? ent.params : {};
      if (!this.initializedEntities.has(ent.id)) {
        this.initializedEntities.add(ent.id);
        const st = { id: Number(ent.id), name: ent.name || "" };
        Object.assign(st, paramsObj);
        this.entityStates.set(ent.id, st);
        stepMutated = true;
        const ctx = makeCtx(ent.id, ent.script_path, false, paramsObj, st);
        invokeHook(mod, ctx, st, "on_ready", []);
      }
      // M07: If `on_ready` destroyed this entity, do NOT invoke the phase hook on the same step!
      if (destroyedThisStep.has(Number(ent.id))) continue;
      const st = this.entityStates.get(ent.id);
      const ctx = makeCtx(ent.id, ent.script_path, false, paramsObj, st);
      if (req.phase === "physics_tick") {
        invokeHook(mod, ctx, st, "on_physics_tick", [req.dt || 0]);
      } else if (req.phase === "frame") {
        invokeHook(mod, ctx, st, "on_frame", [req.dt || 0]);
      } else if (req.phase === "late_frame") {
        invokeHook(mod, ctx, st, "on_late_frame", [req.dt || 0]);
      } else if (req.phase === "scene_loaded") {
        invokeHook(mod, ctx, st, "on_scene_loaded", [req.extra?.scene_uri || ""]);
      }
    }

    return finishStep();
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
          globalThis.__splaxLuauBridge = {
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
      console.info("[SplaX] Official luau_vm.wasm not packaged; using LuauWebRuntime:", err?.message || err);
    }
  }

  // 2. Boot deterministic zero-dependency Luau transpiler VM
  const rt = new LuauWebRuntime();
  globalThis.__splaxLuauBridge = rt;
  return rt.mode;
}
