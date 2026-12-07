/* 显示页面：放在外接显示器上全屏使用。
   待机：黑屏提示；检查屏幕 / 标定：在屏幕上依次显示标定目标；实时叠加：场景画面 + 注视气泡。
   所有状态都由控制台经服务端下发，这里只负责显示。 */
(function () {
  'use strict';
  var GP = window.GazePreview, CS = window.CalibrationSlides;
  function $(id) { return document.getElementById(id); }
  var stage = $('stage'), slide = $('slide'), hud = $('hud'), settings = {};
  var state = { mode: 'idle', video: null, gaze: null, run: null, tracker: null,
                frames: 0, fpsAt: 0, fps: 0, frameTime: 0, gazeAt: 0, lastNow: performance.now() };
  var renderer;
  try { renderer = new GP.Renderer(stage); }
  catch (error) { $('error').textContent = error.message; return; }
  var clock = new GP.Clock();

  function post(path, body) {
    return fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                         body: JSON.stringify(body || {}), keepalive: true }).catch(function () {});
  }

  function applySettings(next) {
    var key;
    for (key in next) settings[key] = next[key];
    for (key in GP.BUBBLE) if (!(key in settings)) settings[key] = GP.BUBBLE[key];
    document.body.classList.toggle('show-hud', !!settings.readouts);
    document.body.classList.toggle('show-eye', !!settings.eye_inset);
    var image = $('eyeImage');
    if (settings.eye_inset && !image.hasAttribute('src')) image.src = '/stream/eye';
    if (!settings.eye_inset && image.hasAttribute('src')) image.removeAttribute('src');
  }

  function onGaze(event) {
    var samples;
    try { samples = JSON.parse(event.data); } catch (error) { return; }
    var now = performance.now();
    if (state.tracker) state.tracker.push(samples, now);
    state.gazeAt = now;
    if (settings.eye_inset) drawEye(samples[samples.length - 1]);
  }

  function drawEye(sample) {
    var ctx = $('eyeEllipse').getContext('2d'), e = sample && sample.e;
    ctx.clearRect(0, 0, 320, 240);
    if (!e) return;
    ctx.strokeStyle = '#00ff50'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.ellipse(e[0], e[1], e[2], e[3], e[4] * Math.PI / 180, 0, Math.PI * 2); ctx.stroke();
  }

  function startVideo() {
    if (state.video || state.mode !== 'overlay') return;
    state.frames = 0; state.fpsAt = performance.now(); state.frameTime = 0;
    var stream = GP.readMultipart('/stream/scene', function (bytes, stamp) {
      state.frameTime = stamp; state.frames++;
      createImageBitmap(new Blob([bytes], { type: 'image/jpeg' })).then(function (bitmap) {
        if (state.video === stream) renderer.setFrame(bitmap); else bitmap.close();
      }).catch(function () {});
    }, function () {            // 连接断了：只要还在实时预览，半秒后重连
      if (state.video === stream) state.video = null;
      setTimeout(startVideo, 500);
    });
    state.video = stream;
  }

  function startGaze() {
    if (state.gaze || state.mode !== 'overlay') return;
    var source = new EventSource('/stream/gaze');
    source.addEventListener('gaze', onGaze);        // 断开后浏览器会自己重连
    state.gaze = source;
  }

  function stopStreams() {
    if (state.video) { state.video.stop(); state.video = null; }
    if (state.gaze) { state.gaze.close(); state.gaze = null; }
    state.tracker = null; state.frameTime = 0;
    renderer.setFrame(null);
  }

  function setMode(mode) {
    if (state.mode === mode) return;
    state.mode = mode; document.body.setAttribute('data-mode', mode);
    if (mode === 'overlay') { state.tracker = new GP.Tracker(settings); startVideo(); startGaze(); }
    else { stopStreams(); state.run = null; }
    if (mode === 'check') CS.drawSlide(slide, { x_norm: 0.5, y_norm: 0.5 });
    if (mode === 'calibrate' && !state.run) CS.drawSlide(slide, null);     // a finished schedule: plain slide, waiting for what comes next
  }

  /* 按日程在屏幕上依次显示目标；每换一个目标就向服务端上报一次，由服务端记录时间。 */
  function runSchedule(schedule, token) {
    var line = CS.timeline(schedule.slides), run = { token: token, start: performance.now(), line: line, index: null };
    state.run = run; stopStreams();
    state.mode = 'calibrate'; document.body.setAttribute('data-mode', 'calibrate');
    CS.drawSlide(slide, null);
    requestAnimationFrame(function tick(now) {
      if (state.run !== run) return;
      var t = (now - run.start) / 1000, current = null, i;
      for (i = 0; i < line.steps.length; i++) {
        if (t >= line.steps[i].t0) current = line.steps[i]; else break;
      }
      if (current && current.index !== run.index) {
        run.index = current.index; CS.drawSlide(slide, current.target);
        if (current.target) post('/api/live/shown', { token: token, target_id: current.target.target_id });
      }
      if (t < line.total) requestAnimationFrame(tick);
      else { post('/api/live/calibration/done', { token: token }); if (state.run === run) state.run = null; }
    });
  }

  function updateHud(now) {
    if (!settings.readouts) { hud.textContent = ''; return; }
    var age = state.frameTime ? Math.max(0, Math.round(clock.now() - state.frameTime)) : null;
    hud.textContent = '画面 ' + (state.fps || 0).toFixed(1) + ' 帧/秒 · 画面延迟约 ' + (age === null ? '—' : age) + ' 毫秒' +
                      ' · 注视数据 ' + (state.gazeAt ? Math.round(now - state.gazeAt) : '—') + ' 毫秒前';
  }

  function loop(now) {
    var dt = Math.min(0.05, Math.max(0.001, (now - state.lastNow) / 1000));
    state.lastNow = now;
    var view = state.tracker ? state.tracker.frame(dt, now) : { trail: null, opacity: 0, clock: 0, motion: 0 };
    renderer.draw(view, settings);
    if (state.mode === 'overlay' && now - state.fpsAt >= 500) {
      state.fps = state.frames * 1000 / (now - state.fpsAt); state.frames = 0; state.fpsAt = now;
      updateHud(now);
    }
    requestAnimationFrame(loop);
  }

  function fullscreen() {
    var root = document.documentElement;
    if (document.fullscreenElement) document.exitFullscreen(); else if (root.requestFullscreen) root.requestFullscreen();
  }

  var control = new EventSource('/stream/display');       // 来自控制台的状态
  control.addEventListener('state', function (e) { var d = JSON.parse(e.data); applySettings(d.settings || {}); setMode(d.mode); });
  control.addEventListener('settings', function (e) { applySettings(JSON.parse(e.data)); });
  control.addEventListener('schedule', function (e) { var d = JSON.parse(e.data); runSchedule(d.schedule, d.token); });
  control.addEventListener('cancel', function () { state.run = null; });
  $('fullscreen').addEventListener('click', fullscreen);
  document.addEventListener('keydown', function (e) { if (e.key === 'f' || e.key === 'F') fullscreen(); });
  setInterval(function () { clock.ping(); }, 2000); clock.ping();
  requestAnimationFrame(loop);
})();
