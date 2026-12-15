// SplaX Lite — Zero-Dependency Pure-JS WebGL2 3DGS / Pixel-GS Interactive Player
// Strict-CSP & Offline-Sandbox compliant:
// - ZERO WASM, ZERO WebGPU requirement, ZERO eval / new Function, ZERO network calls.
// - Works in Xiaohongshu Builder Hub WebView, Bilibili MiniGame (`bl.createCanvas()`),
//   and standard mobile/desktop browsers (with automatic Canvas 2D fallback).

(function (root) {
  "use strict";

  var B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  var B64_LUT = new Uint8Array(128);
  for (var i = 0; i < B64_CHARS.length; i++) B64_LUT[B64_CHARS.charCodeAt(i)] = i;

  function decodeBase64(str) {
    var clean = String(str || "").replace(/[^A-Za-z0-9+/=]/g, "");
    var len = clean.length;
    var pad = clean.endsWith("==") ? 2 : (clean.endsWith("=") ? 1 : 0);
    var out = new Uint8Array(((len * 3) >> 2) - pad);
    var p = 0;
    for (var i = 0; i < len; i += 4) {
      var a = B64_LUT[clean.charCodeAt(i)];
      var b = B64_LUT[clean.charCodeAt(i + 1)];
      var c = B64_LUT[clean.charCodeAt(i + 2)];
      var d = B64_LUT[clean.charCodeAt(i + 3)];
      var triple = (a << 18) | (b << 12) | (c << 6) | d;
      if (p < out.length) out[p++] = (triple >> 16) & 255;
      if (p < out.length) out[p++] = (triple >> 8) & 255;
      if (p < out.length) out[p++] = triple & 255;
    }
    return out;
  }

  function decodeSpxlV1(bytes) {
    if (!bytes || bytes.byteLength < 40) {
      throw new Error("Invalid SPXL payload (too small)");
    }
    var dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (
      bytes[0] !== 83 || bytes[1] !== 80 || bytes[2] !== 88 || bytes[3] !== 76 // "SPXL"
    ) {
      throw new Error("Invalid SPXL magic header");
    }
    var count = dv.getUint32(8, true);
    var bmin = [dv.getFloat32(16, true), dv.getFloat32(20, true), dv.getFloat32(24, true)];
    var bmax = [dv.getFloat32(28, true), dv.getFloat32(32, true), dv.getFloat32(36, true)];
    var span = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];

    var pos = new Float32Array(count * 3);
    var scale = new Float32Array(count * 3);
    var normal = new Float32Array(count * 3);
    var color = new Float32Array(count * 4);
    var corr = new Float32Array(count * 3);

    var off = 40;
    var LOG_MIN = -9.0;
    var LOG_SPAN = 12.0; // -9..3
    for (var i = 0; i < count; i++) {
      var px = bmin[0] + (dv.getUint16(off, true) / 65535.0) * span[0];
      var py = bmin[1] + (dv.getUint16(off + 2, true) / 65535.0) * span[1];
      var pz = bmin[2] + (dv.getUint16(off + 4, true) / 65535.0) * span[2];
      pos[i * 3] = px;
      pos[i * 3 + 1] = py;
      pos[i * 3 + 2] = pz;

      scale[i * 3] = Math.pow(2.0, LOG_MIN + (bytes[off + 6] / 255.0) * LOG_SPAN);
      scale[i * 3 + 1] = Math.pow(2.0, LOG_MIN + (bytes[off + 7] / 255.0) * LOG_SPAN);
      scale[i * 3 + 2] = Math.pow(2.0, LOG_MIN + (bytes[off + 8] / 255.0) * LOG_SPAN);

      var nx = dv.getInt8(off + 9) / 127.0;
      var ny = dv.getInt8(off + 10) / 127.0;
      var nz = dv.getInt8(off + 11) / 127.0;
      var nlen = Math.hypot(nx, ny, nz) || 1.0;
      normal[i * 3] = nx / nlen;
      normal[i * 3 + 1] = ny / nlen;
      normal[i * 3 + 2] = nz / nlen;

      color[i * 4] = bytes[off + 12] / 255.0;
      color[i * 4 + 1] = bytes[off + 13] / 255.0;
      color[i * 4 + 2] = bytes[off + 14] / 255.0;
      color[i * 4 + 3] = Math.max(0.05, bytes[off + 15] / 255.0);

      corr[i * 3] = dv.getInt8(off + 16) / 127.0;
      corr[i * 3 + 1] = dv.getInt8(off + 17) / 127.0;
      corr[i * 3 + 2] = dv.getInt8(off + 18) / 127.0;
      off += 20;
    }

    return { count: count, bmin: bmin, bmax: bmax, pos: pos, scale: scale, normal: normal, color: color, corr: corr };
  }

  function hexToRgb01(hex) {
    var s = String(hex || "#0d1117").replace("#", "");
    if (s.length === 3) s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
    var v = parseInt(s, 16);
    if (isNaN(v)) return [0.05, 0.07, 0.09];
    return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }

  function lookAtMat4(eye, target, up) {
    var zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    var zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;
    var xx = up[1] * zz - up[2] * zy;
    var xy = up[2] * zx - up[0] * zz;
    var xz = up[0] * zy - up[1] * zx;
    var xl = Math.hypot(xx, xy, xz) || 1;
    xx /= xl; xy /= xl; xz /= xl;
    var yx = zy * xz - zz * xy;
    var yy = zz * xx - zx * xz;
    var yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1
    ]);
  }

  function perspectiveMat4(fovRad, aspect, near, far) {
    var f = 1.0 / Math.tan(fovRad * 0.5);
    var nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }

  var VS_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_quad;
layout(location = 1) in vec3 a_pos;
layout(location = 2) in vec3 a_scale;
layout(location = 3) in vec3 a_normal;
layout(location = 4) in vec4 a_color;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_viewport;
uniform float u_focal;
uniform vec3 u_lightDir;
uniform vec3 u_lightColor;
uniform float u_lightIntensity;
uniform float u_time;

out vec2 v_uv;
out vec4 v_color;

void main() {
  vec4 viewPos = u_view * vec4(a_pos, 1.0);
  if (viewPos.z >= -0.05) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_uv = vec2(0.0);
    v_color = vec4(0.0);
    return;
  }
  vec4 clip = u_proj * viewPos;
  vec2 ndc = clip.xy / clip.w;

  // Approximate view-space splat radius from 3D scale axes
  float radiusWorld = max(max(a_scale.x, a_scale.y), a_scale.z) * 1.65;
  float radiusPx = clamp((radiusWorld * u_focal) / max(-viewPos.z, 0.1), 1.25, u_viewport.y * 0.18);
  vec2 offsetNdc = (a_quad * radiusPx * 2.0) / u_viewport;

  gl_Position = vec4(ndc + offsetNdc, clip.z / clip.w, 1.0);
  v_uv = a_quad * 2.2;

  // Directional + hemisphere shading for crisp 3D depth perception
  vec3 n = normalize(a_normal);
  vec3 l = normalize(u_lightDir);
  float ndl = max(dot(n, l), 0.0);
  float hemi = 0.5 + 0.5 * n.y;
  vec3 ambient = mix(vec3(0.18, 0.22, 0.30), vec3(0.50, 0.56, 0.66), hemi);
  vec3 lit = a_color.rgb * (ambient + u_lightColor * (ndl * u_lightIntensity * 0.82));
  // Subtle ACES-like filmic curve
  lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14);
  v_color = vec4(clamp(lit, 0.0, 1.0), a_color.a);
}
`;

  var FS_SRC = `#version 300 es
precision mediump float;
in vec2 v_uv;
in vec4 v_color;
out vec4 outColor;

void main() {
  float r2 = dot(v_uv, v_uv);
  if (r2 > 4.5) discard;
  float g = exp(-0.5 * r2);
  float a = v_color.a * g;
  if (a < 0.02) discard;
  outColor = vec4(v_color.rgb * a, a);
}
`;

  function compileShader(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      var log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error("WebGL2 shader compile failed: " + log);
    }
    return s;
  }

  function createWebGL2Renderer(canvas, splats, bgRgb) {
    var gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance"
    });
    if (!gl) return null;

    var vs = compileShader(gl, gl.VERTEX_SHADER, VS_SRC);
    var fs = compileShader(gl, gl.FRAGMENT_SHADER, FS_SRC);
    var prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error("WebGL2 program link failed: " + gl.getProgramInfoLog(prog));
    }

    var vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    var quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    var quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    var count = splats.count;
    // Interleaved sorted instance buffer: pos(3) + scale(3) + normal(3) + color(4) = 13 floats
    var instData = new Float32Array(Math.max(1, count) * 13);
    var instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, instData.byteLength, gl.DYNAMIC_DRAW);

    var stride = 13 * 4;
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 12);
    gl.vertexAttribDivisor(2, 1);

    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 24);
    gl.vertexAttribDivisor(3, 1);

    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, stride, 36);
    gl.vertexAttribDivisor(4, 1);

    gl.bindVertexArray(null);

    var uniforms = {
      view: gl.getUniformLocation(prog, "u_view"),
      proj: gl.getUniformLocation(prog, "u_proj"),
      viewport: gl.getUniformLocation(prog, "u_viewport"),
      focal: gl.getUniformLocation(prog, "u_focal"),
      lightDir: gl.getUniformLocation(prog, "u_lightDir"),
      lightColor: gl.getUniformLocation(prog, "u_lightColor"),
      lightIntensity: gl.getUniformLocation(prog, "u_lightIntensity"),
      time: gl.getUniformLocation(prog, "u_time")
    };

    var BUCKETS = 1024;
    var bucketCounts = new Int32Array(BUCKETS);
    var bucketOffsets = new Int32Array(BUCKETS);
    var depths = new Float32Array(count);
    var sortedIdx = new Int32Array(count);

    return {
      backend: "WebGL2",
      render: function (width, height, view, proj, fovRad, light, timeSec) {
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        gl.viewport(0, 0, width, height);
        gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (count === 0) return;

        // O(N) back-to-front counting sort in view Z
        var m2 = view[2], m6 = view[6], m10 = view[10], m14 = view[14];
        var minZ = 1e9, maxZ = -1e9;
        var pos = splats.pos;
        for (var i = 0; i < count; i++) {
          var z = m2 * pos[i * 3] + m6 * pos[i * 3 + 1] + m10 * pos[i * 3 + 2] + m14;
          depths[i] = z;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
        }
        var invSpan = (BUCKETS - 1) / Math.max(maxZ - minZ, 1e-4);
        bucketCounts.fill(0);
        for (var i = 0; i < count; i++) {
          var b = Math.floor((depths[i] - minZ) * invSpan);
          if (b < 0) b = 0;
          else if (b >= BUCKETS) b = BUCKETS - 1;
          bucketCounts[b]++;
        }
        var acc = 0;
        for (var b = 0; b < BUCKETS; b++) {
          bucketOffsets[b] = acc;
          acc += bucketCounts[b];
        }
        for (var i = 0; i < count; i++) {
          var b = Math.floor((depths[i] - minZ) * invSpan);
          if (b < 0) b = 0;
          else if (b >= BUCKETS) b = BUCKETS - 1;
          sortedIdx[bucketOffsets[b]++] = i;
        }

        var scale = splats.scale;
        var normal = splats.normal;
        var color = splats.color;
        for (var i = 0; i < count; i++) {
          var si = sortedIdx[i];
          var d = i * 13;
          var p3 = si * 3;
          var c4 = si * 4;
          instData[d] = pos[p3];
          instData[d + 1] = pos[p3 + 1];
          instData[d + 2] = pos[p3 + 2];
          instData[d + 3] = scale[p3];
          instData[d + 4] = scale[p3 + 1];
          instData[d + 5] = scale[p3 + 2];
          instData[d + 6] = normal[p3];
          instData[d + 7] = normal[p3 + 1];
          instData[d + 8] = normal[p3 + 2];
          instData[d + 9] = color[c4];
          instData[d + 10] = color[c4 + 1];
          instData[d + 11] = color[c4 + 2];
          instData[d + 12] = color[c4 + 3];
        }

        gl.useProgram(prog);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniformMatrix4fv(uniforms.view, false, view);
        gl.uniformMatrix4fv(uniforms.proj, false, proj);
        gl.uniform2f(uniforms.viewport, width, height);
        gl.uniform1f(uniforms.focal, height / (2.0 * Math.tan(fovRad * 0.5)));
        gl.uniform3f(uniforms.lightDir, light.dir[0], light.dir[1], light.dir[2]);
        gl.uniform3f(uniforms.lightColor, light.color[0], light.color[1], light.color[2]);
        gl.uniform1f(uniforms.lightIntensity, light.intensity);
        gl.uniform1f(uniforms.time, timeSec);

        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, instData);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        gl.bindVertexArray(null);
      }
    };
  }

  function createCanvas2DRenderer(canvas, splats, bgHex) {
    var ctx = canvas.getContext("2d");
    if (!ctx) return null;
    var count = splats.count;
    var order = new Array(count);
    for (var i = 0; i < count; i++) order[i] = i;

    return {
      backend: "Canvas2D",
      render: function (width, height, view, _proj, fovRad, light) {
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        ctx.fillStyle = bgHex || "#0d1117";
        ctx.fillRect(0, 0, width, height);
        if (count === 0) return;

        var focal = height / (2.0 * Math.tan(fovRad * 0.5));
        var pos = splats.pos, scale = splats.scale, color = splats.color, normal = splats.normal;
        var depths = new Float32Array(count);
        for (var i = 0; i < count; i++) {
          depths[i] = view[2] * pos[i * 3] + view[6] * pos[i * 3 + 1] + view[10] * pos[i * 3 + 2] + view[14];
        }
        order.sort(function (a, b) { return depths[a] - depths[b]; });

        var cx = width * 0.5, cy = height * 0.5;
        for (var k = 0; k < count; k++) {
          var i = order[k];
          var vz = depths[i];
          if (vz >= -0.05) continue;
          var x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
          var vx = view[0] * x + view[4] * y + view[8] * z + view[12];
          var vy = view[1] * x + view[5] * y + view[9] * z + view[13];
          var sx = cx + (vx / -vz) * focal;
          var sy = cy - (vy / -vz) * focal;
          var rad = Math.max(1.2, Math.min(height * 0.12, (Math.max(scale[i * 3], scale[i * 3 + 1], scale[i * 3 + 2]) * 1.5 * focal) / -vz));
          if (sx + rad < 0 || sx - rad > width || sy + rad < 0 || sy - rad > height) continue;
          var ndl = Math.max(0, normal[i * 3] * light.dir[0] + normal[i * 3 + 1] * light.dir[1] + normal[i * 3 + 2] * light.dir[2]);
          var shade = 0.45 + ndl * 0.65;
          var r = Math.min(255, Math.round(color[i * 4] * shade * 255));
          var g = Math.min(255, Math.round(color[i * 4 + 1] * shade * 255));
          var b = Math.min(255, Math.round(color[i * 4 + 2] * shade * 255));
          ctx.fillStyle = "rgba(" + r + "," + g + "," + b + "," + color[i * 4 + 3].toFixed(2) + ")";
          ctx.beginPath();
          ctx.arc(sx, sy, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };
  }

  function createLitePlayer(options) {
    var canvas = options.canvas;
    var scenePayload = options.scenePayload || root.__SPLAX_LITE_SCENE__;
    if (!canvas || !scenePayload) {
      throw new Error("SplaX Lite requires a canvas and scenePayload");
    }

    var meta = scenePayload.meta || {};
    var spxlBytes = scenePayload.spxl_bytes
      ? new Uint8Array(scenePayload.spxl_bytes)
      : decodeBase64(scenePayload.spxl_b64 || "");
    var splats = decodeSpxlV1(spxlBytes);

    var bgHex = options.backgroundHex || "#0d1117";
    var bgRgb = hexToRgb01(bgHex);
    var pixelScale = Math.max(1, Math.min(4, Number(options.pixelScale || 2)));
    var autoRotate = options.autoRotate !== false;

    var renderer = createWebGL2Renderer(canvas, splats, bgRgb) || createCanvas2DRenderer(canvas, splats, bgHex);
    if (!renderer) {
      throw new Error("Neither WebGL2 nor Canvas2D context is available");
    }

    var cam = meta.camera || { pos: [0, 2, 5], target: [0, 0, 0], fov_deg: 50 };
    var target = [cam.target[0], cam.target[1], cam.target[2]];
    var dx = cam.pos[0] - target[0], dy = cam.pos[1] - target[1], dz = cam.pos[2] - target[2];
    var dist = Math.max(0.5, Math.hypot(dx, dy, dz));
    var yaw = Math.atan2(dx, dz);
    var pitch = Math.asin(Math.max(-0.98, Math.min(0.98, dy / dist)));
    var initOrbit = { yaw: yaw, pitch: pitch, dist: dist, target: target.slice() };
    var fovRad = ((cam.fov_deg || 50) * Math.PI) / 180.0;
    var light = meta.light || { dir: [0.45, 0.82, 0.35], color: [1, 0.98, 0.94], intensity: 1.25 };

    var shakeAmp = 0;
    var shakeTimer = 0;
    var aotRuntime = null;
    if (typeof root.__SPLAX_CREATE_AOT_RUNTIME__ === "function") {
      aotRuntime = root.__SPLAX_CREATE_AOT_RUNTIME__({
        onLog: options.onLog,
        onUiSetText: options.onUiSetText,
        onUiSetProgress: options.onUiSetProgress,
        onUiSetVisible: options.onUiSetVisible,
        onBusEmit: options.onBusEmit,
        onCameraShake: function (amp, dur) { shakeAmp = Math.max(shakeAmp, amp || 0.08); shakeTimer = Math.max(shakeTimer, dur || 0.25); },
        onStorageGet: options.storage && options.storage.get ? options.storage.get : null,
        onStorageSet: options.storage && options.storage.set ? options.storage.set : null
      });
      aotRuntime.start(meta.autoloads || [], meta.entity_scripts || [], meta.startup_scene);
    }

    var frames = 0;
    var startMs = Date.now();
    var lastMs = startMs;
    var stopped = false;

    function getSize() {
      if (typeof options.getViewportSize === "function") {
        var sz = options.getViewportSize();
        return {
          w: Math.max(64, Math.floor(sz.width / pixelScale)),
          h: Math.max(64, Math.floor(sz.height / pixelScale))
        };
      }
      var cw = (canvas.clientWidth || canvas.width || 390);
      var ch = (canvas.clientHeight || canvas.height || 844);
      var dpr = Math.min(2, (typeof root.devicePixelRatio === "number" ? root.devicePixelRatio : 1));
      return {
        w: Math.max(64, Math.floor((cw * dpr) / pixelScale)),
        h: Math.max(64, Math.floor((ch * dpr) / pixelScale))
      };
    }

    function publishTelemetry() {
      root.__splaxLiteTelemetry = {
        ready: true,
        backend: renderer.backend,
        frames: frames,
        splats: splats.count,
        scene: meta.scene_name || "SplaX",
        pixelScale: pixelScale,
        aotModules: aotRuntime ? aotRuntime.modules : [],
        yaw: Number(yaw.toFixed(3)),
        pitch: Number(pitch.toFixed(3)),
        dist: Number(dist.toFixed(3))
      };
    }

    var raf = typeof root.requestAnimationFrame === "function"
      ? function (cb) { return root.requestAnimationFrame(cb); }
      : function (cb) { return setTimeout(cb, 16); };

    function tick() {
      if (stopped) return;
      var now = Date.now();
      var dt = Math.max(0.001, Math.min(0.1, (now - lastMs) / 1000.0));
      lastMs = now;

      if (autoRotate) yaw += dt * 0.28;
      if (aotRuntime) aotRuntime.step(dt, meta.autoloads || [], meta.entity_scripts || []);

      var sz = getSize();
      var sx = 0, sy = 0;
      if (shakeTimer > 0) {
        shakeTimer = Math.max(0, shakeTimer - dt);
        sx = (Math.random() - 0.5) * shakeAmp;
        sy = (Math.random() - 0.5) * shakeAmp;
      }
      var cp = Math.cos(pitch);
      var eye = [
        target[0] + Math.sin(yaw) * cp * dist + sx,
        target[1] + Math.sin(pitch) * dist + sy,
        target[2] + Math.cos(yaw) * cp * dist
      ];
      var view = lookAtMat4(eye, target, [0, 1, 0]);
      var proj = perspectiveMat4(fovRad, sz.w / Math.max(1, sz.h), 0.05, 500.0);

      renderer.render(sz.w, sz.h, view, proj, fovRad, light, (now - startMs) / 1000.0);
      frames++;
      if (frames <= 5 || frames % 15 === 0) {
        publishTelemetry();
        if (frames === 1 && typeof options.onReady === "function") {
          options.onReady(root.__splaxLiteTelemetry);
        }
      }
      raf(tick);
    }

    raf(tick);

    return {
      backend: renderer.backend,
      meta: meta,
      splatCount: splats.count,
      orbit: function (deltaX, deltaY) {
        autoRotate = false;
        yaw -= deltaX * 0.008;
        pitch = Math.max(-1.45, Math.min(1.45, pitch + deltaY * 0.008));
        publishTelemetry();
      },
      zoom: function (factor) {
        dist = Math.max(0.4, Math.min(80.0, dist * factor));
        publishTelemetry();
      },
      resetCamera: function () {
        yaw = initOrbit.yaw;
        pitch = initOrbit.pitch;
        dist = initOrbit.dist;
        target = initOrbit.target.slice();
        publishTelemetry();
      },
      setPixelScale: function (ps) {
        pixelScale = Math.max(1, Math.min(4, Number(ps) || 1));
        publishTelemetry();
      },
      toggleAutoRotate: function () {
        autoRotate = !autoRotate;
        return autoRotate;
      },
      emitBus: function (topic, payload) {
        if (aotRuntime) aotRuntime.emitBus(topic, payload);
      },
      destroy: function () {
        stopped = true;
      }
    };
  }

  root.SplaXLite = {
    createPlayer: createLitePlayer,
    decodeSpxlV1: decodeSpxlV1,
    decodeBase64: decodeBase64
  };
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
