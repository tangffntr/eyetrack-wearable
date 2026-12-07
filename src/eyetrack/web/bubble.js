/* 注视气泡：用显卡（WebGL）绘制。
   算法逐项移植自 src/eyetrack/presentation.py 的 GazeBubble、bubble_opacity 和 draw_bubble，
   观感与离线生成的 03 号预览视频一致。气泡的尺寸参数以 1280x720 的画面为单位：
   场景坐标按场景画面的实际尺寸（相机的 1920x1080 像素除以 1.5）换算到这个单位后再使用。 */
(function (global) {
  'use strict';
  var BUBBLE = { radius: 72, follow_speed: 12, trail_ms: 200, glow: 32, wobble: 6 };
  var MAX_POINTS = 14, HISTORY_STEP_S = 0.014, SUBSTEP_S = 1 / 240;
  var FRESH_S = 0.05, HOLD_S = 0.15, FADE_S = 0.2, HOLD_OPACITY = 0.5;
  var SCENE_W = 1920, SCENE_H = 1080, REF_W = 1280, REF_H = 720;
  var DRAWN = { mapped_in_support: true, extrapolated: true };

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function hypot(x, y) { return Math.sqrt(x * x + y * y); }

  /* 显示滤波：用带阻尼的弹簧追赶注视点，并保留一小段轨迹；静止时轨迹收拢成一个圆。 */
  function GazeBubble(settings) {
    this.s = settings; this.alive = false;
    this.xy = [0, 0]; this.v = [0, 0]; this.target = [0, 0];
    this.motion = 0; this.history = []; this.clock = 0; this._acc = 0;
  }
  GazeBubble.prototype.start = function (xy) {
    this.alive = true; this.xy = xy.slice(); this.target = xy.slice(); this.v = [0, 0]; this.motion = 0;
    this.history = [{ p: xy.slice(), age: 0 }]; this._acc = 0;
  };
  GazeBubble.prototype.chase = function (xy) { this.target = xy.slice(); };
  GazeBubble.prototype.advance = function (seconds) {
    var steps = Math.max(1, Math.ceil(seconds / SUBSTEP_S)), dt = seconds / steps;
    for (var i = 0; i < steps; i++) this._step(dt);
  };
  GazeBubble.prototype._step = function (dt) {
    var dx = this.target[0] - this.xy[0], dy = this.target[1] - this.xy[1], distance = hypot(dx, dy);
    var speed = this.s.follow_speed * (distance > 180 ? 1.32 : distance > 80 ? 1.14 : 1);
    this.v[0] += (speed * speed * dx - 2 * speed * this.v[0]) * dt;
    this.v[1] += (speed * speed * dy - 2 * speed * this.v[1]) * dt;
    this.xy[0] += this.v[0] * dt; this.xy[1] += this.v[1] * dt;
    var moving = clamp((hypot(this.v[0], this.v[1]) - 35) / 420, 0, 1);
    this.motion += (moving - this.motion) * (1 - Math.exp(-(moving > this.motion ? 12 : 7) * dt));
    this.clock += dt; this._acc += dt;
    var life = this.s.trail_ms / 1000, kept = [];
    for (var i = 0; i < this.history.length; i++) { this.history[i].age += dt; if (this.history[i].age <= life) kept.push(this.history[i]); }
    this.history = kept;
    if (this._acc >= HISTORY_STEP_S || !this.history.length) {
      this.history.unshift({ p: this.xy.slice(), age: 0 });
      if (this.history.length > MAX_POINTS) this.history.length = MAX_POINTS;
      this._acc = 0;
    } else this.history[0] = { p: this.xy.slice(), age: 0 };
  };
  GazeBubble.prototype.trail = function () {
    var out = [], head = this.history[0].p;
    for (var n = 0; n < this.history.length; n++) {
      var h = this.history[n];
      if (n === 0) { out.push([h.p, 1]); continue; }
      var progress = Math.min(h.age / (this.s.trail_ms / 1000), 1);
      var presence = clamp((hypot(h.p[0] - head[0], h.p[1] - head[1]) - 2) / 18, 0, 1);
      out.push([h.p, 1.08 * Math.pow(1 - progress, 0.92) * presence * Math.sqrt(this.motion)]);
    }
    return out;
  };

  /* 没有新样本多久之后变暗、消失：眨眼期间保持半透明，然后淡出。 */
  function bubbleOpacity(idle) {
    if (idle < FRESH_S) return 1;
    if (idle <= HOLD_S) return HOLD_OPACITY;
    if (idle <= HOLD_S + FADE_S) return HOLD_OPACITY * (1 - (idle - HOLD_S) / FADE_S);
    return 0;
  }

/* 把一串注视样本交给气泡，并在每一帧里推进气泡。scene 是场景画面的尺寸（像素）：注视坐标以它为单位，
   相机是 1920x1080，合成画面是 960x540。 */
function Tracker(settings, scene) {
  this.settings = settings; this.scene = scene || [SCENE_W, SCENE_H]; this.bubble = null; this.lastValid = -1e9;
  this.total = 0; this.valid = 0; this.counts = {}; this.lastStatus = '无样本'; this.lastSample = null;
}
Tracker.prototype.push = function (samples, nowMs) {
  var kx = REF_W / this.scene[0], ky = REF_H / this.scene[1];
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i]; this.total++; this.lastStatus = s.s; this.lastSample = s;
    this.counts[s.s] = (this.counts[s.s] || 0) + 1;
    if (DRAWN[s.s] && isFinite(s.x) && isFinite(s.y)) {
      var xy = [s.x * kx, s.y * ky];
        if (!this.bubble || !this.bubble.alive) { this.bubble = new GazeBubble(this.settings); this.bubble.start(xy); }
        else this.bubble.chase(xy);
        this.lastValid = nowMs; this.valid++;
      }
    }
  };
  Tracker.prototype.frame = function (dt, nowMs) {
    var b = this.bubble;
    if (!b || !b.alive) return { trail: null, opacity: 0, clock: 0, motion: 0 };
    b.advance(Math.min(dt, 0.05));
    var opacity = bubbleOpacity((nowMs - this.lastValid) / 1000);
    if (opacity <= 0) { b.alive = false; return { trail: null, opacity: 0, clock: 0, motion: 0 }; }
    return { trail: b.trail(), opacity: opacity, clock: b.clock, motion: b.motion };
  };

  var VERT = [
    'attribute vec2 aPos;',
    'uniform vec2 uCanvas;',
    'varying vec2 vPos;',
    'void main() {',
    '  vPos = (aPos * 0.5 + 0.5) * uCanvas + 0.5;',
    '  gl_Position = vec4(aPos, 0.0, 1.0);',
    '}'].join('\n');
  var FRAG = [
    'precision highp float;',
    'varying vec2 vPos;',
    'uniform vec2 uCanvas;',
    'uniform vec4 uRect;',
    'uniform sampler2D uScene;',
    'uniform float uHasFrame;',
    'uniform vec2 uPoints[14];',
    'uniform float uWeight[14];',
    'uniform int uCount;',
    'uniform float uRadius;',
    'uniform float uGlow;',
    'uniform float uWobble;',
    'uniform float uMotion;',
    'uniform float uClock;',
    'uniform float uOpacity;',
    'void main() {',
    // vPos counts from the bottom of the canvas; the picture and the scene pixels count from the top: turn it here,
    // so the picture stands upright and the bubble lands where the gaze point is in the scene.
    '  vec2 uv = vec2(vPos.x - uRect.x, uRect.y + uRect.w - vPos.y) / uRect.zw;',
    '  vec3 colour = vec3(0.0);',
    '  if (uHasFrame > 0.5 && uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {',
    '    colour = texture2D(uScene, uv).rgb;',
    '    if (uCount > 0 && uOpacity > 0.0) {',
    '      vec2 q = uv * vec2(1280.0, 720.0);',
    '      float glow = uGlow / 28.0;',
    '      float field = 0.0;',
    '      for (int i = 0; i < 14; i++) {',
    '        if (i >= uCount) break;',
    '        float r = uRadius * 0.96 * (1.0 - 0.44 * float(i) / 13.0);',
    '        vec2 d = (q - uPoints[i]) / r;',
    '        field += uWeight[i] * exp(-0.5 * dot(d, d));',
    '      }',
    '      vec2 newest = uPoints[0];',
    '      float theta = atan(q.y - newest.y, q.x - newest.x);',
    '      float organic = sin(3.0 * theta + 0.72 * uClock) * 0.55 + sin(5.0 * theta - 0.43 * uClock) * 0.3',
    '                    + sin((q.x + q.y) * 0.012 + 0.31 * uClock) * 0.15;',
    '      float threshold = 0.6 + organic * (uWobble / 100.0) * uMotion;',
    '      float distance = abs(field - threshold);',
    '      float edge = exp(-pow(distance / 0.036, 2.0));',
    '      float nearGlow = exp(-distance / max(0.055, glow * 0.012));',
    '      float farGlow = exp(-distance / max(0.1, glow * 0.026));',
    '      float inside = clamp((field - (threshold - 0.2)) / 0.22, 0.0, 1.0);',
    '      inside = inside * inside * (3.0 - 2.0 * inside);',
    '      float alpha = clamp(edge * 0.96 + nearGlow * 0.34 + farGlow * 0.09 + inside * 0.48, 0.0, 0.96) * uOpacity;',
    '      float blend = clamp(edge + nearGlow * 0.65, 0.0, 1.0);',
    '      vec3 cool = vec3(1.0, 0.80, 0.45);',
    '      vec3 mist = vec3(1.0, 0.58, 0.20);',
    '      vec3 ink = vec3(0.005, 0.009, 0.015);',
    '      vec3 bubble = cool * (edge * 1.25 + nearGlow * 0.34) + mist * (farGlow * 0.1);',
    '      bubble = ink * (1.0 - blend) + bubble * blend;',
    '      colour = bubble * alpha + colour * (1.0 - alpha);',
    '    }',
    '  }',
    '  gl_FragColor = vec4(colour, 1.0);',
    '}'].join('\n');

  function compile(gl, type, source) {
    var shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('着色器编译失败：' + gl.getShaderInfoLog(shader));
    return shader;
  }

  /* 场景画面保持 16:9 铺满画布，四周留黑边。 */
  function fitRect(w, h) {
    var rw = w, rh = w * SCENE_H / SCENE_W;
    if (rh > h) { rh = h; rw = h * SCENE_W / SCENE_H; }
    return { x: (w - rw) / 2, y: (h - rh) / 2, w: rw, h: rh };
  }

  /* 一块画布上的全部绘制：场景纹理和气泡，一次着色器绘制完成。 */
  function Renderer(canvas) {
    var options = { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false };
    var gl = canvas.getContext('webgl', options) || canvas.getContext('experimental-webgl', { alpha: false });
    if (!gl) throw new Error('当前浏览器或显卡不支持 WebGL，无法绘制注视气泡');
    this.canvas = canvas; this.gl = gl;
    var program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('着色器链接失败：' + gl.getProgramInfoLog(program));
    gl.useProgram(program); this.program = program;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    var aPos = gl.getAttribLocation(program, 'aPos');
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    this.u = {};
    var names = ['uCanvas', 'uRect', 'uScene', 'uHasFrame', 'uPoints', 'uWeight', 'uCount', 'uRadius', 'uGlow', 'uWobble', 'uMotion', 'uClock', 'uOpacity'];
    for (var i = 0; i < names.length; i++) this.u[names[i]] = gl.getUniformLocation(program, names[i]);
    this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);   // blend the camera's values as they are, like the offline video
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.uniform1i(this.u.uScene, 0);
    this.frame = null; this.uploaded = null; this.hasFrame = false;
    this.points = new Float32Array(MAX_POINTS * 2); this.weights = new Float32Array(MAX_POINTS);
    gl.clearColor(0, 0, 0, 1);
  }
  Renderer.prototype.setFrame = function (bitmap) {
    if (this.frame && this.frame !== this.uploaded && this.frame.close) this.frame.close();   // 还没画出来就被替换的帧
    this.frame = bitmap;
    if (!bitmap) {   // 离开实时预览：清掉上一帧，画面回到黑屏
      if (this.uploaded && this.uploaded.close) this.uploaded.close();
      this.uploaded = null; this.hasFrame = false;
    }
  };
  Renderer.prototype.draw = function (view, settings) {
    var gl = this.gl, canvas = this.canvas, dpr = global.devicePixelRatio || 1;
    var w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.program);
    if (this.frame && this.frame !== this.uploaded) {
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.frame);
      if (this.uploaded && this.uploaded.close) this.uploaded.close();
      this.uploaded = this.frame; this.hasFrame = true;
    }
    var rect = fitRect(w, h), n = 0;
    this.points.fill(0); this.weights.fill(0);
    if (view.trail) {
      for (; n < view.trail.length && n < MAX_POINTS; n++) {
        this.points[2 * n] = view.trail[n][0][0]; this.points[2 * n + 1] = view.trail[n][0][1]; this.weights[n] = view.trail[n][1];
      }
    }
    gl.uniform2f(this.u.uCanvas, w, h);
    gl.uniform4f(this.u.uRect, rect.x, rect.y, rect.w, rect.h);
    gl.uniform1f(this.u.uHasFrame, this.hasFrame ? 1 : 0);
    gl.uniform2fv(this.u.uPoints, this.points);
    gl.uniform1fv(this.u.uWeight, this.weights);
    gl.uniform1i(this.u.uCount, n);
    gl.uniform1f(this.u.uRadius, settings.radius);
    gl.uniform1f(this.u.uGlow, settings.glow);
    gl.uniform1f(this.u.uWobble, settings.wobble);
    gl.uniform1f(this.u.uMotion, view.motion);
    gl.uniform1f(this.u.uClock, view.clock);
    gl.uniform1f(this.u.uOpacity, view.opacity);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  };

  /* 读取 HTTP 分段 MJPEG 流：每来一帧调用 onFrame(字节, 采集时间戳)。 */
  function readMultipart(url, onFrame, onDone) {
    var controller = { stopped: false, abort: new AbortController() }, decoder = new TextDecoder('ascii');
    function findHeaderEnd(arr) {
      for (var i = 0; i + 3 < arr.length; i++) if (arr[i] === 13 && arr[i + 1] === 10 && arr[i + 2] === 13 && arr[i + 3] === 10) return i;
      return -1;
    }
    function pump(reader, buffer) {
      if (controller.stopped) return;
      return reader.read().then(function (result) {
        if (result.done) { if (onDone) onDone(); return; }
        var next = new Uint8Array(buffer.length + result.value.length);
        next.set(buffer); next.set(result.value, buffer.length); buffer = next;
        for (;;) {
          var head = findHeaderEnd(buffer);
          if (head < 0) break;
          var lines = decoder.decode(buffer.subarray(0, head)).split('\r\n'), length = -1, stamp = 0, m;
          for (var i = 0; i < lines.length; i++) {
            m = /^content-length:\s*(\d+)/i.exec(lines[i]); if (m) length = parseInt(m[1], 10);
            m = /^x-frame-time:\s*(\d+)/i.exec(lines[i]); if (m) stamp = parseInt(m[1], 10);
          }
          if (length < 0) { buffer = buffer.subarray(head + 4); continue; }
          if (buffer.length < head + 4 + length) break;
          onFrame(buffer.slice(head + 4, head + 4 + length), stamp);
          buffer = buffer.subarray(head + 4 + length);
        }
        return pump(reader, buffer);
      });
    }
    fetch(url, { signal: controller.abort.signal, cache: 'no-store' }).then(function (response) {
      return pump(response.body.getReader(), new Uint8Array(0));
    }).catch(function (error) { if (!controller.stopped && onDone) onDone(error); });
    controller.stop = function () { controller.stopped = true; controller.abort.abort(); };
    return controller;
  }

  /* 浏览器时钟与服务端时钟的差，用来把帧的采集时间换算到本机，估算画面延迟。 */
  function Clock() { this.offset = 0; this.best = Infinity; }
  Clock.prototype.ping = function () {
    var self = this, sent = Date.now();
    return fetch('/api/ping', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}', cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var back = Date.now(), rtt = back - sent;
        if (typeof d.t === 'number' && rtt < self.best) { self.best = rtt; self.offset = d.t - (sent + rtt / 2); }
      }).catch(function () {});
  };
  Clock.prototype.now = function () { return Date.now() + this.offset; };

  global.GazePreview = { BUBBLE: BUBBLE, GazeBubble: GazeBubble, bubbleOpacity: bubbleOpacity, Tracker: Tracker,
                         Renderer: Renderer, readMultipart: readMultipart, Clock: Clock };
})(window);
