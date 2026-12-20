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
const __SPLAX_ENV = Symbol("luau_closure_env");
function __bindEnv(fn, env) {
  if (typeof fn === "function" && env) {
    fn[__SPLAX_ENV] = env;
  }
  return fn;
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
function __tbl(arr, kv, allocFn, hookGen) {
  const o = {};
  if (hookGen !== undefined) o[__HOOK_GEN] = hookGen;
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
  if (allocFn) allocFn(count * 64);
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

function __makeStdlib(logs, sourceName, moduleLoader, allocFn, mutFn) {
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
      if (allocFn) allocFn(64);
      if (mutFn) mutFn(t);
      if (valOpt === undefined) {
        t[n + 1] = posOrVal;
      } else {
        const pos = Math.max(1, Math.min(n + 1, Number(posOrVal)));
        for (let i = n; i >= pos; i--) t[i + 1] = t[i];
        t[pos] = valOpt;
      }
    },
    remove: (t, posOpt) => {
      const n = __len(t);
      if (n === 0) return undefined;
      if (mutFn) mutFn(t);
      const pos = posOpt === undefined ? n : Number(posOpt);
      if (pos < 1 || pos > n) return undefined;
      const removed = t[pos];
      for (let i = pos; i < n; i++) t[i] = t[i + 1];
      delete t[n];
      return removed;
    },
    concat: (t, sep = "", i = 1, j = __len(t)) => {
      const parts = [];
      for (let k = i; k <= j; k++) parts.push(String(t[k] ?? ""));
      const res = parts.join(sep);
      if (allocFn) allocFn(res.length * 2 + 16);
      return res;
    },
    sort: (t, cmp) => {
      const n = __len(t);
      const arr = [];
      for (let i = 1; i <= n; i++) arr.push(t[i]);
      arr.sort(cmp ? (a, b) => (__truthy(cmp(a, b)) ? -1 : __truthy(cmp(b, a)) ? 1 : 0) : (a, b) => (a < b ? -1 : a > b ? 1 : 0));
      for (let i = 0; i < n; i++) t[i + 1] = arr[i];
    },
    clone: (t) => {
      if (t && typeof t === "object") {
        const keys = Object.keys(t);
        if (allocFn) allocFn((keys.length + 1) * 64);
        return { ...t };
      }
      return t;
    },
    find: (t, needle, init = 1) => {
      const n = __len(t);
      for (let i = init; i <= n; i++) if (t[i] === needle) return i;
      return undefined;
    },
    clear: (t) => {
      if (t && typeof t === "object") for (const k of Object.keys(t)) delete t[k];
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
      if (allocFn) allocFn(str.length * count * 2 + 16);
      return str.repeat(count);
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
    Vector3: { new: (x = 0, y = 0, z = 0) => __tbl([x, y, z]) },
  };
}

// ── Compact Luau Tokenizer & Recursive-Descent Transpiler to JS ──
const LUAU_KEYWORDS = new Set([
  "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
  "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true",
  "until", "while", "continue",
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
  const fresh = (p = "_t") => `${p}${tmpId++}`;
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

  function parseBlock(stopWords) {
    const out = [];
    while (!is("eof")) {
      while (eat("op", ";")) {}
      if (is("eof") || (cur().t === "kw" && stopWords.includes(cur().v))) break;
      out.push(parseStmt());
    }
    return out.join("\n");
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

  let nextFrameId = 1;
  const fnFrames = [];

  function parseFuncBody(prependSelf = false) {
    const params = parseParams();
    if (prependSelf && params[0] !== "self") params.unshift("self");
    for (let i = 0; i < fnFrames.length; i++) fnFrames[i].hasChildFn = true;
    const parentFrame = fnFrames.length > 0 ? fnFrames[fnFrames.length - 1] : null;
    const fid = nextFrameId++;
    const frame = {
      id: fid,
      envVar: fresh("_env"),
      hasChildFn: false,
      locals: new Set(params.filter((p) => !p.startsWith("..."))),
    };
    fnFrames.push(frame);
    let body = parseBlock(["end"]);
    fnFrames.pop();
    expect("kw", "end");
    const markerRe = new RegExp(`/\\*SPLAX_ENV_${fid}:([A-Za-z_][A-Za-z0-9_]*)\\*/`, "g");
    let envSetup = "";
    if (frame.hasChildFn) {
      const paramGetters = params
        .filter((p) => !p.startsWith("..."))
        .map((p) => `() => ${p}`)
        .join(", ");
      const parentRef = parentFrame ? parentFrame.envVar : "null";
      envSetup = `const ${frame.envVar} = { p: ${parentRef}, g: [${paramGetters}] };\n`;
      body = body.replace(markerRe, (_, name) => ` ${frame.envVar}.g.push(() => ${name});`);
    } else {
      body = body.replace(markerRe, "");
    }
    const fnExpr = `function(${params.join(", ")}) {\n__enter(); try {\n${envSetup}${body}\n} finally { __exit(); }\n}`;
    return parentFrame ? `__bindEnv(${fnExpr}, ${parentFrame.envVar})` : fnExpr;
  }

  function parseStmt() {
    if ((is("id", "export") && toks[pos + 1]?.v === "type") || (is("id", "type") && toks[pos + 1]?.t === "id")) {
      if (is("id", "export")) pos++;
      pos++;
      skipTypeStatement();
      return "";
    }
    if (eat("kw", "local")) {
      const curFrame = fnFrames.length > 0 ? fnFrames[fnFrames.length - 1] : null;
      if (eat("kw", "function")) {
        const name = expect("id").v;
        if (curFrame) curFrame.locals.add(name);
        const decl = `let ${name} = ${parseFuncBody(false)};`;
        return curFrame ? `${decl}/*SPLAX_ENV_${curFrame.id}:${name}*/` : `${decl} __regRoot(() => ${name});`;
      }
      const names = [];
      do {
        names.push(expect("id").v);
        if (eat("op", ":")) skipTypeAnnotation();
      } while (eat("op", ","));
      if (curFrame) {
        for (const n of names) curFrame.locals.add(n);
      }
      const regSuffix = curFrame
        ? names.map((n) => `/*SPLAX_ENV_${curFrame.id}:${n}*/`).join("")
        : " " + names.map((n) => `__regRoot(() => ${n});`).join(" ");
      if (eat("op", "=")) {
        const exprs = parseExprList();
        if (names.length === 1 && exprs.length === 1) {
          return `let ${names[0]} = __first(${exprs[0]});${regSuffix}`;
        }
        return compileMultiAssign(names, exprs, true) + regSuffix;
      }
      return names.map((n) => `let ${n} = undefined;`).join(" ") + regSuffix;
    }
    if (eat("kw", "function")) {
      let target = expect("id").v;
      let isMethod = false;
      while (eat("op", ".")) {
        target += `.${expect("id").v}`;
      }
      if (eat("op", ":")) {
        target += `.${expect("id").v}`;
        isMethod = true;
      }
      return emitAssign(target, parseFuncBody(isMethod));
    }
    if (eat("kw", "if")) {
      let js = `if (__truthy(${parseExpr()})) {\n`;
      expect("kw", "then");
      js += parseBlock(["elseif", "else", "end"]) + "\n}";
      while (eat("kw", "elseif")) {
        js += ` else if (__truthy(${parseExpr()})) {\n`;
        expect("kw", "then");
        js += parseBlock(["elseif", "else", "end"]) + "\n}";
      }
      if (eat("kw", "else")) {
        js += ` else {\n${parseBlock(["end"])}\n}`;
      }
      expect("kw", "end");
      return js;
    }
    if (eat("kw", "while")) {
      const cond = parseExpr();
      expect("kw", "do");
      const body = parseBlock(["end"]);
      expect("kw", "end");
      return `while (__truthy(${cond})) {\n__tick();\n${body}\n}`;
    }
    if (eat("kw", "repeat")) {
      const body = parseBlock(["until"]);
      expect("kw", "until");
      const cond = parseExpr();
      return `do {\n__tick();\n${body}\n} while (!__truthy(${cond}));`;
    }
    if (eat("kw", "do")) {
      const body = parseBlock(["end"]);
      expect("kw", "end");
      return `{\n${body}\n}`;
    }
    if (eat("kw", "for")) {
      const curFrame = fnFrames.length > 0 ? fnFrames[fnFrames.length - 1] : null;
      const firstVar = expect("id").v;
      if (curFrame) curFrame.locals.add(firstVar);
      if (eat("op", ":")) skipTypeAnnotation();
      if (eat("op", "=")) {
        const start = parseExpr();
        expect("op", ",");
        const limit = parseExpr();
        const step = eat("op", ",") ? parseExpr() : "1";
        expect("kw", "do");
        const body = parseBlock(["end"]);
        expect("kw", "end");
        const sVar = fresh("_step");
        const lVar = fresh("_lim");
        return `{ let ${sVar} = ${step}; let ${lVar} = ${limit}; for (let ${firstVar} = ${start}; ${sVar} >= 0 ? ${firstVar} <= ${lVar} : ${firstVar} >= ${lVar}; ${firstVar} += ${sVar}) {\n__tick();\n${body}\n} }`;
      } else {
        const vars = [firstVar];
        while (eat("op", ",")) {
          const vn = expect("id").v;
          if (curFrame) curFrame.locals.add(vn);
          vars.push(vn);
          if (eat("op", ":")) skipTypeAnnotation();
        }
        expect("kw", "in");
        const iter = parseExprList();
        expect("kw", "do");
        const body = parseBlock(["end"]);
        expect("kw", "end");
        const row = fresh("_row");
        const assign = vars.map((v, idx) => `let ${v} = ${row}[${idx}];`).join(" ");
        return `for (const ${row} of (${iter[0]})) {\n__tick();\n${assign}\n${body}\n}`;
      }
    }
    if (eat("kw", "return")) {
      if (is("eof") || (cur().t === "kw" && ["end", "else", "elseif", "until"].includes(cur().v)) || is("op", ";")) {
        return "return undefined;";
      }
      const vals = parseExprList();
      if (vals.length === 1) return `return ${vals[0]};`;
      return `return __mret(${vals.join(", ")});`;
    }
    if (eat("kw", "break")) return "break;";
    if (eat("kw", "continue")) return "continue;";

    // Assignment or Call expression
    const lhs = [parseSuffixedExpr()];
    if (is("op", "+=") || is("op", "-=") || is("op", "*=") || is("op", "/=")) {
      const op = eat("op").v;
      const rhs = parseExpr();
      return emitAssign(lhs[0], `(${lhs[0]}) ${op[0]} (${rhs})`);
    }
    while (eat("op", ",")) {
      lhs.push(parseSuffixedExpr());
    }
    if (eat("op", "=")) {
      const rhs = parseExprList();
      if (lhs.length === 1 && rhs.length === 1) {
        return emitAssign(lhs[0], `__first(${rhs[0]})`);
      }
      return compileMultiAssign(lhs, rhs, false);
    }
    return `${lhs[0]};`;
  }

  function emitAssign(target, valExpr) {
    const t = target.trim();
    if (t.endsWith("]")) {
      let d = 0;
      let inStr = false;
      for (let i = t.length - 1; i >= 0; i--) {
        const ch = t[i];
        if (ch === '"' && t[i - 1] !== "\\") inStr = !inStr;
        if (inStr) continue;
        if (ch === "]" || ch === ")" || ch === "}") d++;
        else if (ch === "[" || ch === "(" || ch === "{") {
          d--;
          if (d === 0 && ch === "[") {
            const obj = t.slice(0, i);
            const key = t.slice(i + 1, -1);
            return `__set(${obj}, ${key}, ${valExpr});`;
          }
        }
      }
    }
    let d = 0;
    let inStr = false;
    for (let i = t.length - 1; i >= 0; i--) {
      const ch = t[i];
      if (ch === '"' && t[i - 1] !== "\\") inStr = !inStr;
      if (inStr) continue;
      if (ch === "]" || ch === ")" || ch === "}") d++;
      else if (ch === "[" || ch === "(" || ch === "{") d--;
      else if (d === 0 && ch === ".") {
        const obj = t.slice(0, i);
        const prop = t.slice(i + 1);
        if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(prop)) {
          return `__set(${obj}, ${JSON.stringify(prop)}, ${valExpr});`;
        }
        break;
      }
    }
    // R4-02: Rebinding an outer/module-level/captured identifier (e.g. `bag = nil`)
    // marks persistent roots dirty so released tables reclaim heap budget immediately!
    const curFrame = fnFrames.length > 0 ? fnFrames[fnFrames.length - 1] : null;
    if (curFrame && /^[A-Za-z_][A-Za-z0-9_]*$/.test(t) && !curFrame.locals.has(t)) {
      return `(${target} = ${valExpr}, __rebind());`;
    }
    return `${target} = ${valExpr};`;
  }

  function compileMultiAssign(lhs, rhs, isDecl) {
    const tmp = fresh("_rhs");
    let lines = [];
    if (rhs.length === 1) {
      lines.push(`const ${tmp} = __unpackMret(${rhs[0]});`);
      for (let i = 0; i < lhs.length; i++) {
        lines.push(isDecl ? `let ${lhs[i]} = ${tmp}[${i}];` : emitAssign(lhs[i], `${tmp}[${i}]`));
      }
    } else {
      const evals = rhs.slice(0, -1).map((e) => `__first(${e})`);
      const lastTmp = fresh("_last");
      lines.push(`const ${lastTmp} = __unpackMret(${rhs[rhs.length - 1]});`);
      const combined = [...evals];
      for (let i = 0; combined.length < lhs.length; i++) combined.push(`${lastTmp}[${i}]`);
      lines.push(`const ${tmp} = [${combined.join(", ")}];`);
      for (let i = 0; i < lhs.length; i++) {
        lines.push(isDecl ? `let ${lhs[i]} = ${tmp}[${i}];` : emitAssign(lhs[i], `${tmp}[${i}]`));
      }
    }
    return lines.join(" ");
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
      e = `((() => { const ${t} = ${e}; return __truthy(${t}) ? ${t} : ${r}; })())`;
    }
    return e;
  }
  function parseAnd() {
    let e = parseCmp();
    while (eat("kw", "and")) {
      const r = parseCmp();
      const t = fresh("_and");
      e = `((() => { const ${t} = ${e}; return __truthy(${t}) ? ${r} : ${t}; })())`;
    }
    return e;
  }
  function parseCmp() {
    let e = parseConcat();
    while (cur().t === "op" && ["==", "~=", "<", "<=", ">", ">="].includes(cur().v)) {
      const op = eat("op").v;
      const r = parseConcat();
      const jsOp = op === "~=" ? "!==" : op === "==" ? "===" : op;
      e = `((__first(${e})) ${jsOp} (__first(${r})))`;
    }
    return e;
  }
  function parseConcat() {
    let e = parseAdd();
    if (eat("op", "..")) {
      const r = parseConcat();
      return `__concat(${e}, ${r})`;
    }
    return e;
  }
  function parseAdd() {
    let e = parseMul();
    while (cur().t === "op" && (cur().v === "+" || cur().v === "-")) {
      const op = eat("op").v;
      const r = parseMul();
      e = `(__first(${e}) ${op} __first(${r}))`;
    }
    return e;
  }
  function parseMul() {
    let e = parseUnary();
    while (cur().t === "op" && ["*", "/", "//", "%"].includes(cur().v)) {
      const op = eat("op").v;
      const r = parseUnary();
      if (op === "//") e = `Math.floor(__first(${e}) / __first(${r}))`;
      else e = `(__first(${e}) ${op} __first(${r}))`;
    }
    return e;
  }
  function parseUnary() {
    if (eat("kw", "not")) return `(!__truthy(${parseUnary()}))`;
    if (eat("op", "-")) return `(-__first(${parseUnary()}))`;
    if (eat("op", "#")) return `(__len(${parseUnary()}))`;
    return parsePow();
  }
  function parsePow() {
    let e = parsePrimary();
    if (eat("op", "^")) {
      const r = parseUnary();
      return `Math.pow(__first(${e}), __first(${r}))`;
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
        e = `${e}.${expect("id").v}`;
      } else if (eat("op", "[")) {
        const idx = parseExpr();
        expect("op", "]");
        e = `${e}[__first(${idx})]`;
      } else if (eat("op", ":")) {
        const method = expect("id").v;
        const args = parseCallArgs();
        const recv = fresh("_recv");
        e = `((() => { const ${recv} = ${e}; return ${recv}.${method}(${[recv, ...args].join(", ")}); })())`;
      } else if (is("op", "(") || is("op", "{") || is("str")) {
        const args = parseCallArgs();
        e = `(${e})(${args.join(", ")})`;
      } else {
        break;
      }
    }
    return e;
  }
  function parseSuffixedExpr() {
    let e = parseAtomExpr();
    while (true) {
      if (eat("op", ".")) {
        e = `${e}.${expect("id").v}`;
      } else if (eat("op", "[")) {
        const idx = parseExpr();
        expect("op", "]");
        e = `${e}[__first(${idx})]`;
      } else if (eat("op", ":")) {
        const method = expect("id").v;
        const args = parseCallArgs();
        const recv = fresh("_recv");
        e = `((() => { const ${recv} = ${e}; return ${recv}.${method}(${[recv, ...args].join(", ")}); })())`;
      } else if (is("op", "(") || is("op", "{") || is("str")) {
        const args = parseCallArgs();
        e = `(${e})(${args.join(", ")})`;
      } else {
        break;
      }
    }
    return e;
  }
  function parseAtomExpr() {
    if (eat("op", "(")) {
      const e = parseExpr();
      expect("op", ")");
      return `(${e})`;
    }
    return expect("id").v;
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
        kv.push(`[__first(${k}), __first(${v})]`);
      } else if (is("id") && toks[pos + 1]?.t === "op" && toks[pos + 1]?.v === "=") {
        const k = eat("id").v;
        eat("op", "=");
        const v = parseExpr();
        kv.push(`[${JSON.stringify(k)}, __first(${v})]`);
      } else {
        arr.push(`__first(${parseExpr()})`);
      }
      if (!eat("op", ",") && !eat("op", ";")) break;
    }
    expect("op", "}");
    return `__tbl([${arr.join(", ")}], [${kv.join(", ")}])`;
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
      let js = `(__truthy(${parseExpr()}) ? (`;
      expect("kw", "then");
      js += `${parseExpr()}) : `;
      while (eat("kw", "elseif")) {
        js += `(__truthy(${parseExpr()}) ? (`;
        expect("kw", "then");
        js += `${parseExpr()}) : `;
      }
      expect("kw", "else");
      js += `(${parseExpr()}))`;
      return js;
    }
    return parseAtomExpr();
  }

  const body = parseBlock(["eof"]);
  return body;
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
      // R4-01: Traverse live closure environments attached via `__bindEnv` so tables retained
      // inside returned factory closures are measured identically to `self.*` and module locals!
      if (t === "function") {
        if (seen.has(cur)) continue;
        seen.add(cur);
        let env = cur[__SPLAX_ENV];
        while (env && !seen.has(env)) {
          seen.add(env);
          const gs = env.g;
          for (let i = 0; i < gs.length; i++) {
            try {
              stack.push(gs[i]());
            } catch (_) {}
          }
          env = env.p;
        }
        continue;
      }
      if (t !== "object") {
        continue;
      }
      if (seen.has(cur)) continue;
      seen.add(cur);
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
    const startMem = this.liveHeapBytes + pendingDelta;
    this._hookGen += 1;
    this._hookMutated = false;
    this._budget = {
      ticks: 0,
      depth: 0,
      maxDepth: 128,
      startMem,
      memBytes: startMem,
      reconciled: false,
      interruptLimit: this.interruptLimit,
      memoryLimitBytes: this.memoryLimitBytes,
      deadlineMs: now() + this.maxStepMs,
      now,
    };
  }

  _endBudget(threw = false) {
    const b = this._budget;
    const allocDelta = b ? Math.max(0, b.memBytes - b.startMem) : 0;
    this._budget = null;
    if (this._hookMutated) {
      // Both normal and throwing persistent mutations can only retain <= allocDelta bytes;
      // defer full deduplicated reconciliation to `finishStep()` (or bounded mid-step check).
      this._stepPendingDelta += allocDelta;
    }
    return allocDelta;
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

  _allocBudget(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return;
    const b = this._budget;
    const limit = b ? b.memoryLimitBytes : this.memoryLimitBytes;
    let next = (b ? b.memBytes : this.liveHeapBytes) + bytes;
    if (next > limit && b && !b.reconciled) {
      const hookLocalAlloc = Math.max(0, b.memBytes - b.startMem) + bytes;
      // R4-02/R4-03: Reconcile immediately if a prior rebind/remove may have freed memory
      // (`_heapMayShrink`), OR at most twice per step if prior hooks accumulated `_stepPendingDelta`
      // (strictly O(1) bounded mid-step scans even under 512-entity quota pressure!).
      const canReconcile = this._heapMayShrink || (this._stepPendingDelta > 0 && this._stepReconciles < 2);
      if (hookLocalAlloc <= limit && canReconcile) {
        b.reconciled = true;
        if (!this._heapMayShrink) this._stepReconciles += 1;
        const exactLive = this._measureReachableHeap(limit + 1);
        this.liveHeapBytes = exactLive;
        this._stepPendingDelta = 0;
        this._heapMayShrink = false;
        b.startMem = exactLive;
        b.memBytes = exactLive + (hookLocalAlloc - bytes);
        next = b.memBytes + bytes;
      }
    }
    if (next > limit) {
      throw new Error(`Luau memory budget exceeded (${limit} bytes)`);
    }
    if (b) {
      b.memBytes = next;
    } else {
      this.liveHeapBytes = next;
    }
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
          `with (env) {\n${jsBody}\n}`,
        );
        this.compiled.set(name, fn);
      }
      const rootGetters = [];
      const regRootFn = (getter) => {
        if (typeof getter === "function") rootGetters.push(getter);
      };
      const allocFn = (bytes) => this._allocBudget(bytes);
      const mutFn = (obj) => {
        if (!obj || typeof obj !== "object" || obj[__HOOK_GEN] !== this._hookGen) {
          this._hookMutated = true;
          this._heapMayShrink = true;
        }
      };
      const rebindFn = () => {
        this._hookMutated = true;
        this._heapMayShrink = true;
      };
      const env = __makeStdlib(logs, () => sourceTag.value, (reqName) => {
        const norm = reqName.replace(/^@game\//, "").replace(/\.luau$/, "");
        return this._compileModule(norm, logs, sourceTag) || {};
      }, allocFn, mutFn);
      const allocTbl = (arr, kv) => __tbl(arr, kv, allocFn, this._hookGen);
      const tickFn = () => this._tickBudget();
      const enterFn = () => this._enterBudget();
      const exitFn = () => this._exitBudget();
      const setFn = (obj, key, val) => {
        if (obj && typeof obj === "object" && !(key in obj) && val !== undefined) {
          this._allocBudget(64);
        }
        // R4-03: Only mark persistent mutation when writing to a pre-existing object (not a fresh
        // hook-local temporary table created in the current `_hookGen`)!
        if (obj && typeof obj === "object" && obj[__HOOK_GEN] !== this._hookGen) {
          this._hookMutated = true;
          if (val === undefined || val === null) {
            this._heapMayShrink = true;
          }
        }
        obj[key] = val;
      };
      const concatFn = (a, b) => {
        const res = String(__first(a)) + String(__first(b));
        this._allocBudget(res.length * 2 + 16);
        return res;
      };
      const exported = fn(env, __mret, __first, __unpackMret, __truthy, __len, allocTbl, tickFn, enterFn, exitFn, setFn, concatFn, regRootFn, __bindEnv, rebindFn) || {};
      this.loadedModules.set(name, exported);
      this.moduleRoots.set(name, rootGetters);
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
        ["custom_params", r.custom_params ? { ...r.custom_params } : undefined],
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
        get_basis_xz: () => ({
          forward: __tbl(snap.camera_forward_xz || [0, -1]),
          right: __tbl(snap.camera_right_xz || [1, 0]),
        }),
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
        const out = {};
        for (const [k, val] of Object.entries(v)) {
          const conv = jsToLuaValue(val);
          if (conv !== undefined) out[k] = conv;
        }
        return out;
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
