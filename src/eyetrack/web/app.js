/* 控制台（单屏）：左边是实时画面和读数，右边是四个步骤；屏幕标定和全屏预览占满整个屏幕。 */
(function () {
  'use strict';
  var GP = window.GazePreview, CS = window.CalibrationSlides, SVG = 'http://www.w3.org/2000/svg';
  var EMPTY_VIEW = { trail: null, opacity: 0, clock: 0, motion: 0 };
  var STATUS_ZH = { mapped_in_support: '标定范围内', extrapolated: '外推', out_of_scene: '出画', low_confidence: '置信度低',
                    implausible_axes: '瞳孔大小异常', invalid_ellipse: '没有检出瞳孔', nonfinite_detection: '检测结果无效',
                    center_out_of_frame: '瞳孔出画', valid: '已检出瞳孔，未标定', no_pupil: '没有检出瞳孔' };
  var SUGGEST_PX = 40;   // 独立检验误差中位数超过这个值时建议重新标定；经验值，没有验证过
  var MIN_STABLE = 30;   // 每个目标至少要有这么多稳定的瞳孔样本（服务端 calibration.py 的 MIN_EYE）

  function $(id) { return document.getElementById(id); }
  function all(selector) { return Array.prototype.slice.call(document.querySelectorAll(selector)); }
  function set(id, value) { $(id).textContent = value == null ? '—' : value; }
  function show(id, visible) { $(id).hidden = !visible; }
  function post(path, body) {
    return fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}), cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .catch(function () { return { ok: false, error: '连不上本地服务' }; });
  }
  function escapeHtml(text) { return String(text).replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); }
  function icon(name) {
    var svg = document.createElementNS(SVG, 'svg'), use = document.createElementNS(SVG, 'use');
    svg.setAttribute('class', 'icon'); svg.setAttribute('aria-hidden', 'true');
    use.setAttribute('href', '#i-' + name); svg.appendChild(use);
    return svg;
  }
  function renderLog(id, lines) {
    $(id).innerHTML = lines.slice().reverse().map(function (line) {
      var parts = String(line).split('  ');
      return '<li><time>' + escapeHtml(parts[0]) + '</time><span>' + escapeHtml(parts.slice(1).join('  ')) + '</span></li>';
    }).join('');
  }

  var toastTimer = 0;
  function toast(message) {
    var box = $('toast'); box.textContent = message; show('toast', true);
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { show('toast', false); }, 4500);
  }

  /* 两种功能：现场实时预览、离线处理 */
  all('.mode').forEach(function (button) {
    button.addEventListener('click', function () { switchView(button.getAttribute('data-view')); });
  });
  function switchView(name) {
    all('.mode').forEach(function (b) { var on = b.getAttribute('data-view') === name; b.classList.toggle('is-on', on); b.setAttribute('aria-pressed', String(on)); });
    $('view-live').hidden = name !== 'live'; $('view-offline').hidden = name !== 'offline'; $('view-dashboard').hidden = name !== 'dashboard';
    if (name === 'dashboard' && window.Dashboard) Dashboard.fetchAndRender($('dashboardRoot'), { api: true });
    syncStreams();
  }

  /* ---------- 状态 ---------- */
  var status = null, cameras = [], camerasChecked = false, renderer = null, lastFailure = '', lastResult = '', glFault = false;
  var settings = { radius: 72, follow_speed: 12, trail_ms: 200, glow: 32, wobble: 6, eye_inset: false, readouts: false };
  var live = { tracker: null, video: null, gaze: null, frames: 0, fpsAt: 0, fps: 0, frameTime: 0, gazeAt: 0, failures: 0, startedAt: 0,
               lastNow: performance.now() };
  var theatre = { mode: null, token: null, run: null, cover: false, hintTimer: 0, request: null };
  var clock = new GP.Clock();
  var off = { key: null, signature: '', state: 'idle', seen: false, upload: false };     // 离线处理：服务端算，这里只显示

  try { renderer = new GP.Renderer($('stage')); }
  catch (error) { glFault = true; $('stageFaultText').textContent = error.message + '。换用 Chrome 或 Edge，并在浏览器设置里打开硬件加速。'; show('stageFault', true); }

  /* ---------- 实时画面 ---------- */
  function startVideo() {
    live.frames = 0; live.fpsAt = performance.now(); live.frameTime = 0;
    var stream = GP.readMultipart('/stream/scene', function (bytes, stamp) {
      live.failures = 0; live.frameTime = stamp; live.frames++;
      createImageBitmap(new Blob([bytes], { type: 'image/jpeg' })).then(function (bitmap) {
        if (live.video === stream && renderer) renderer.setFrame(bitmap); else bitmap.close();
      }).catch(function () {});
    }, function () {                      // 连接断了：只要还在采集，稍后重连；连续失败就报错
      if (live.video === stream) live.video = null;
      live.failures++;
      var delay = Math.min(4000, 500 * Math.pow(2, live.failures - 1));
      setTimeout(function () { if (live.tracker && !live.video) startVideo(); }, delay);
      renderTheatreChrome();
    });
    live.video = stream;
  }
  function startGaze() {
    var source = new EventSource('/stream/gaze');      // 断开后浏览器会自己重连
    source.addEventListener('gaze', function (e) {
      var samples;
      try { samples = JSON.parse(e.data); } catch (error) { return; }
      var now = performance.now();
      if (live.tracker) live.tracker.push(samples, now);
      live.gazeAt = now;
      if (settings.eye_inset) drawEye(samples[samples.length - 1]);
    });
    live.gaze = source;
  }
  /* 采集在运行、这一页看得见的时候才拉视频流 */
  function syncStreams() {
    var want = !!(status && status.capture.running) && !$('view-live').hidden && !document.hidden;
    if (want && !live.tracker && renderer) {
      live.tracker = new GP.Tracker(settings, status.capture.scene_size || [1920, 1080]); live.failures = 0; live.startedAt = performance.now();
      startVideo(); startGaze();
      if (settings.eye_inset) $('eyeImage').setAttribute('src', '/stream/eye');
    } else if (!want && live.tracker) {
      if (live.video) { live.video.stop(); live.video = null; }
      if (live.gaze) { live.gaze.close(); live.gaze = null; }
      $('eyeImage').removeAttribute('src');
      live.tracker = null; renderer.setFrame(null); live.frameTime = 0;
      ['rScene', 'rValid', 'rLatency', 'rStatus', 'rDetected'].forEach(function (id) { set(id, null); });
    }
    renderTheatreChrome();
  }
  document.addEventListener('visibilitychange', syncStreams);

  function drawEye(sample) {
    var ctx = $('eyeEllipse').getContext('2d'), e = sample && sample.e;
    ctx.clearRect(0, 0, 320, 240);
    if (!e) return;
    ctx.strokeStyle = '#3ddc84'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.ellipse(e[0], e[1], e[2], e[3], e[4] * Math.PI / 180, 0, Math.PI * 2); ctx.stroke();
  }

  function readouts() {
    set('rScene', live.fps.toFixed(1));
    set('rValid', live.tracker && live.tracker.total ? Math.round(live.tracker.valid / live.tracker.total * 100) + '%' : null);
    set('rLatency', live.frameTime ? Math.max(0, Math.round(clock.now() - live.frameTime)) : null);
    set('rStatus', live.tracker ? (STATUS_ZH[live.tracker.lastStatus] || live.tracker.lastStatus) : null);
    if (settings.readouts && live.frameTime) {
      $('hud').textContent = '画面 ' + live.fps.toFixed(1) + ' 帧/秒 · 延迟约 ' + Math.max(0, Math.round(clock.now() - live.frameTime)) +
                             ' 毫秒 · 注视数据 ' + (live.gazeAt ? Math.round(performance.now() - live.gazeAt) : '—') + ' 毫秒前';
    }
  }

  function loop(now) {
    var dt = Math.min(0.05, Math.max(0.001, (now - live.lastNow) / 1000));
    live.lastNow = now;
    var view = EMPTY_VIEW;
    if (live.tracker && renderer && (theatre.mode === null || theatre.mode === 'live')) {
      live.tracker.settings = settings; view = live.tracker.frame(dt, now);
      renderer.draw(view, settings);
    }
    if (live.tracker && now - live.fpsAt >= 500) {
      live.fps = live.frames * 1000 / (now - live.fpsAt); live.frames = 0; live.fpsAt = now;
      readouts();
      if (!live.frameTime) renderTheatreChrome();     // 等待画面的提示要随时间变化
    }
    requestAnimationFrame(loop);
  }

  /* ---------- 占满整个屏幕的三种情况：检查屏幕、屏幕标定、全屏预览 ---------- */
  function drawCheckSlide() {
    var s = status && status.screen, caption;
    if (!s) caption = '正在从场景画面里找屏幕 · 按 Esc 返回';
    else if (s.found) caption = '屏幕已识别 · 四角标记 ' + s.markers + '/4 · 目标分数 ' + Number(s.target_score).toFixed(2) +
      ' · 占画面 ' + Math.round(s.fraction[0] * 100) + '% × ' + Math.round(s.fraction[1] * 100) + '% · 按 Esc 返回';
    else caption = '没有识别到屏幕：让显示器完整出现在场景画面里，调高显示器亮度 · 按 Esc 返回';
    CS.drawSlide($('slide'), { x_norm: 0.5, y_norm: 0.5 }, caption);
  }
  function enterTheatre(mode) {
    var el = $('theatre');
    theatre.mode = mode; theatre.cover = false; theatre.request = null; el.classList.remove('is-cover');
    if (el.requestFullscreen) {                 // 浏览器不允许全屏时，退而用覆盖整个页面的方式
      try {
        var request = el.requestFullscreen();
        if (request && request.then) theatre.request = request.then(function () {}, function () { theatre.cover = true; el.classList.add('is-cover'); });
      } catch (error) { theatre.cover = true; el.classList.add('is-cover'); }
    } else { theatre.cover = true; el.classList.add('is-cover'); }
    document.body.classList.add('theatre-open');
    $('slide').hidden = mode === 'live';
    if (mode === 'check') { drawCheckSlide(); post('/api/live/check', { on: true }); }   // 让服务端去场景画面里找屏幕
    if (mode === 'calibrate') CS.drawSlide($('slide'), null);
    if (mode !== 'calibrate') flashHint();      // 标定进行中，屏幕上除了目标什么都不显示
    renderTheatreChrome();
  }
  function closeTheatreDom() {
    if (theatre.mode === 'check') post('/api/live/check', { on: false });
    theatre.mode = null; theatre.cover = false;
    $('theatre').classList.remove('is-cover'); document.body.classList.remove('theatre-open');
    $('slide').hidden = true; clearTimeout(theatre.hintTimer); $('theatreHint').hidden = true;
  }
  function leaveTheatre() {
    closeTheatreDom();
    if (document.fullscreenElement) document.exitFullscreen().catch(function () {});
    renderTheatreChrome();
  }
  function theatreClosed() {                   // 用户按 Esc 退出了全屏
    if (theatre.mode === 'calibrate' && theatre.run) cancelCalibration('已退出全屏，标定没有完成');
    closeTheatreDom(); renderTheatreChrome(); render();
  }
  document.addEventListener('fullscreenchange', function () {
    if (document.fullscreenElement !== $('theatre') && theatre.mode && !theatre.cover) theatreClosed();
  });
  document.addEventListener('keydown', function (e) {
    var typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName);
    if (e.key === 'Escape' && theatre.mode && theatre.cover) theatreClosed();
    if ((e.key === 'f' || e.key === 'F') && !typing && !$('view-live').hidden) {
      if (theatre.mode === 'live') leaveTheatre();
      else if (!theatre.mode && status && status.capture.running) enterTheatre('live');
    }
  });
  window.addEventListener('resize', function () { if (theatre.mode === 'check') drawCheckSlide(); });
  function flashHint() {
    show('theatreHint', true); clearTimeout(theatre.hintTimer);
    theatre.hintTimer = setTimeout(function () { show('theatreHint', false); }, 2600);
  }
  /* 画面区域里什么时候显示什么：空、等待、出错、画面上的小工具 */
  function renderTheatreChrome() {
    var running = !!(status && status.capture.running), inTheatre = theatre.mode !== null;
    var waiting = running && !live.frameTime;
    show('stageEmpty', !inTheatre && !running && !glFault);
    show('stageWait', !inTheatre && waiting);
    if (waiting) set('stageWaitText', live.startedAt && performance.now() - live.startedAt > 15000
      ? '等待超过 15 秒：检查相机是否被其他程序占用，或换一个 USB 口' : '正在等待相机画面');
    show('stageFault', glFault || (live.failures >= 3 && !live.frameTime));
    if (live.failures >= 3 && !live.frameTime) $('stageFaultText').textContent = '连续 ' + live.failures + ' 次连不上画面流。检查采集是否还在运行，然后重试。';
    show('fullPreview', !inTheatre && running);
    var eye = settings.eye_inset && running && (!inTheatre || theatre.mode === 'live'), image = $('eyeImage');
    show('eyeBox', eye);
    if (eye && !image.hasAttribute('src')) image.setAttribute('src', '/stream/eye');
    if (!eye && image.hasAttribute('src')) image.removeAttribute('src');
    show('hud', settings.readouts && running && inTheatre && theatre.mode === 'live');
  }

  /* ---------- 屏幕标定：目标依次占满屏幕，每换一个目标向服务端上报一次 ---------- */
  function startCalibration() {
    enterTheatre('calibrate');                 // 必须在点击事件里请求全屏
    post('/api/live/calibrate').then(function (d) {
      if (!d.ok) { toast(d.error || '标定没有开始'); leaveTheatre(); return; }
      theatre.token = d.token;
      var begin = function () {                 // 等全屏切换完成再开始计时：第一个目标出现时屏幕已经是全屏
        if (theatre.mode !== 'calibrate') { post('/api/live/calibration/cancel', { token: d.token }); return; }
        var line = CS.timeline(d.schedule.slides), run = { token: d.token, start: performance.now(), line: line, index: null };
        theatre.run = run;
        requestAnimationFrame(function tick(now) {
          if (theatre.run !== run) return;
          var t = (now - run.start) / 1000, current = null, i;
          for (i = 0; i < line.steps.length; i++) { if (t >= line.steps[i].t0) current = line.steps[i]; else break; }
          if (current && current.index !== run.index) {
            run.index = current.index;
            if (current.target) post('/api/live/shown', { token: d.token, target_id: current.target.target_id });
          }
          if (current) CS.drawSlide($('slide'), current.target);      // 每帧重画：进入全屏的过程中画布大小会变
          if (t < line.total) requestAnimationFrame(tick);
          else {
            theatre.run = null;
            post('/api/live/calibration/done', { token: d.token });
            leaveTheatre(); openStep('calibration');
          }
        });
      };
      if (theatre.request) theatre.request.then(begin); else begin();
    });
  }
  function cancelCalibration(reason) {
    var token = theatre.token;
    theatre.run = null;
    if (token) post('/api/live/calibration/cancel', { token: token, reason: reason });
    if (reason) toast(reason);
  }

  /* ---------- 右侧的四个步骤：同一时间只展开一步 ---------- */
  function openStep(name) {
    all('.step[data-step]').forEach(function (li) {
      var on = li.getAttribute('data-step') === name;
      li.classList.toggle('is-open', on); li.querySelector('.step-head').setAttribute('aria-expanded', String(on));
    });
  }
  all('.step-head').forEach(function (button) {
    button.addEventListener('click', function () {
      var li = button.parentElement;
      if (li.classList.contains('is-open')) openStep(null); else openStep(li.getAttribute('data-step'));
    });
  });
  /* 状态同时用图标和文字表示，不只靠颜色。tone：''、'ok'、'warn'、'bad' */
  function setState(id, text, tone) {
    var el = $(id), mark = tone === 'ok' ? 'check' : (tone === 'warn' || tone === 'bad') ? 'alert' : null;
    el.className = 'state' + (tone ? ' is-' + tone : ''); el.textContent = '';
    if (mark) el.appendChild(icon(mark));
    el.appendChild(document.createTextNode(text));
  }
  function markDone(step, done) {
    document.querySelector('.step[data-step="' + step + '"]').classList.toggle('is-done', !!done);
  }
  function figure(value, label) {
    return '<div class="figure"><span class="value">' + (value == null ? '—' : Number(value).toFixed(1)) + '</span><span class="label">' + label + '</span></div>';
  }
  function renderResult(r) {
    var purpose = { fit: '拟合', validation_unseen: '独立检验' }, loo = r.cross_validated_by_target || {}, frames = r.eye_frames || {};
    var px = function (v) { return v == null ? '—' : Number(v).toFixed(1); };
    var average = function (index) { return Math.round(counted.reduce(function (sum, c) { return sum + c[index]; }, 0) / counted.length); };
    var counted = r.rows.map(function (row) { return frames[row.target_id]; }).filter(Boolean);     // 旧的标定结果没有记样本数
    var rows = r.rows.map(function (row) {
      var cross = row.used_for_fit && loo[row.target_id] != null ? px(loo[row.target_id]) : '—';
      var note = row.role === 'fit' && !row.used_for_fit ? '（不稳定，未参与拟合）' : '';
      var count = frames[row.target_id];
      return '<tr><td>' + escapeHtml(row.target_id) + '</td><td>' + purpose[row.role] + note + '</td><td class="num">' + cross +
             '</td><td class="num">' + px(row.center_error_px) + '</td><td class="num">' + (count ? count[1] + ' / ' + count[0] : '—') + '</td></tr>';
    }).join('');
    var sampling = counted.length ? '每个目标的取样窗口里眼相机平均送来 ' + average(0) + ' 帧，其中 ' + average(1) + ' 帧给出稳定的瞳孔样本' +
      '（至少 ' + MIN_STABLE + ' 个才可用）。窗口内每一帧都会用到，实时检测没跟上的帧在标定结束后补检。' : '';
    var held = r.held_out.median_px, good = held != null && held <= SUGGEST_PX;
    var advice = r.suggestion || (held == null ? '这次没有独立检验点，无法给出建议。'
      : good ? '可以开始实时预览。'
             : '建议重新标定：独立检验点的偏差偏大。摘下眼镜重新戴好，正对显示器坐稳后再试一次。');
    var percent = function (v) { return Math.round(v * 100) + '%'; };
    $('calResult').innerHTML =
      '<div class="figures">' + figure(r.in_sample.median_px, '拟合点误差') + figure(r.cross_validated.median_px, '留一交叉验证') +
      figure(held, '独立检验点误差') + '</div>' +
      '<p class="note">三个数字都是误差的中位数，单位是场景画面的像素。最大值：拟合点 ' + px(r.in_sample.max_px) + '，留一 ' + px(r.cross_validated.max_px) +
      '，独立检验 ' + px(r.held_out.max_px) + '。标定覆盖画面的 ' + percent(r.coverage[0]) + ' × ' + percent(r.coverage[1]) + '（宽 × 高）。</p>' +
      (sampling ? '<p class="note">' + sampling + '</p>' : '') +
      '<p class="verdict ' + (good ? 'is-ok' : 'is-warn') + '"><svg class="icon" aria-hidden="true"><use href="#i-' + (good ? 'check' : 'alert') +
      '"></use></svg><span>' + advice + '</span></p>' +
      '<details><summary>每个目标的偏差</summary><table><thead><tr><th scope="col">目标</th><th scope="col">用途</th><th scope="col" class="num">留一交叉验证</th>' +
      '<th scope="col" class="num">中心偏差</th><th scope="col" class="num">稳定样本 / 窗口帧数</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<p class="note">' + escapeHtml(r.source) + '。数字只对显示器所在的距离有效。</p></details>';
  }

  /* 把服务端状态画到页面上 */
  function render() {
    if (!status) return;
    var s = status, running = s.capture.running, cal = s.calibration, screen = s.screen, p = cal.progress;
    var source = s.capture.source;
    $('conn').className = 'conn' + (running ? ' is-live' : '');
    set('connText', !running ? '服务已连接' : source === 'synthetic' ? '合成画面 · 采集中' : source === 'replay' ? '录像回放 · 采集中' : '采集中');
    if (theatre.mode && theatre.mode !== 'calibrate' && !running) leaveTheatre();       // 采集停了（比如相机断了），全屏画面随之退出
    set('rEye', running ? Number(s.capture.eye_fps).toFixed(1) : null);
    set('rDetected', running && s.capture.eye_detected_fps ? Number(s.capture.eye_detected_fps).toFixed(1) : null);
    if (live.tracker && s.capture.scene_size) live.tracker.scene = s.capture.scene_size;   // gaze comes in pixels of the scene picture as it is
    var needCameras = !s.source_mode || s.source_mode === 'camera';        // 合成画面和录像回放不需要相机
    show('startCapture', !running); show('stopCapture', running);
    $('startCapture').disabled = needCameras && !camerasChecked;
    var modeName = { synthetic: '合成画面', replay: '录像回放' }[s.source_mode] || '';
    $('emptyStart').textContent = modeName ? '启动采集' : '检查相机';
    $('sceneCamera').parentElement.hidden = !needCameras; $('eyeCamera').parentElement.hidden = !needCameras;
    show('checkCameras', needCameras);
    if (!needCameras && !$('cameraInfo').dataset.note) {                     // 合成画面、录像回放：没有相机可选，说清楚
      $('cameraInfo').dataset.note = '1'; $('cameraInfo').textContent = '这是' + modeName + '模式，不读取相机。接相机使用请双击“启动.bat”。';
    }
    setState('stCamera', running ? '采集中' : !needCameras ? modeName : camerasChecked ? '找到 ' + cameras.length + ' 路' : '未检查', running || !needCameras || camerasChecked ? 'ok' : '');
    markDone('camera', running);
    $('checkScreen').disabled = !running;
    if (!running) setState('stScreen', '先启动采集', '');
    else if (!screen) setState('stScreen', '未检查', '');
    else if (screen.found) setState('stScreen', '屏幕已识别', 'ok');
    else setState('stScreen', '没有识别到屏幕', 'warn');
    markDone('screen', !!(screen && screen.found));
    $('startCalibration').disabled = !running || cal.state === 'finishing'; $('loadMapping').disabled = !running || cal.state === 'finishing';
    show('calProgress', cal.state === 'running' || cal.state === 'finishing');
    if (cal.state === 'running') {
      setState('stCalibration', p ? '标定中 ' + p.shown + '/' + p.total : '标定中', '');
      if (p) set('calProgress', '正在显示第 ' + Math.min(p.shown + 1, p.total) + ' / ' + p.total + ' 个目标 · 已用 ' + p.elapsed_s + ' / ' + p.total_s + ' 秒');
    } else if (cal.state === 'finishing') {
      setState('stCalibration', '正在计算结果', '');
      set('calProgress', '目标都已显示完，正在补检实时检测没跟上的瞳孔样本，再把它们和目标位置配对、拟合映射并计算准确度，约需几秒。');
    } else if (cal.state === 'done') setState('stCalibration', '已标定', 'ok');
    else if (cal.state === 'failed') setState('stCalibration', '中止', 'bad');
    else setState('stCalibration', '未标定', '');
    markDone('calibration', cal.state === 'done');
    show('calResult', !!cal.result);
    if (cal.result && JSON.stringify(cal.result) !== lastResult) { lastResult = JSON.stringify(cal.result); renderResult(cal.result); }
    if (cal.state === 'running' && !theatre.run && theatre.mode !== 'calibrate') cancelCalibration();     // 不是这一页在跑的标定（比如页面刷新过）
    if (cal.state === 'failed' && theatre.run) { theatre.run = null; leaveTheatre(); }                     // 服务端判定中止，比如这一页被切到了后台
    if (cal.state === 'failed' && cal.message !== lastFailure) { lastFailure = cal.message; toast(cal.message || '标定中止'); }
    $('startPreview').disabled = !running;
    setState('stPreview', theatre.mode === 'live' ? '全屏中' : !running ? '未开始' : cal.state === 'done' ? '可预览' : '没有标定',
             theatre.mode === 'live' ? 'ok' : '');
    renderLog('log', s.log || []);
    if (s.settings && !settingsLoaded) adoptSettings(s.settings);
    if ($('record').checked !== !!s.record) $('record').checked = !!s.record;          // 以服务端为准：停止采集后录像开关会复位
    $('previewHint').textContent = s.recording ? '正在录像，停止采集或关掉开关时写完，文件在 recordings\\' + s.recording + '。眼镜挪动过后要重新标定，标定只对显示器所在的距离有效。'
                                                : '眼镜挪动过后要重新标定。标定只对显示器所在的距离有效。';
    renderSaved(s.active_mapping);
    renderOffline(s.offline);
    renderTheatreChrome();
  }

  /* 开关和滑块的取值以服务端保存的为准（刷新页面后不丢） */
  var settingsLoaded = false;
  function adoptSettings(saved) {
    settingsLoaded = true;
    for (var key in saved) if (key in settings) settings[key] = saved[key];
    [['eyeInset', 'eye_inset'], ['readouts', 'readouts']].forEach(function (pair) { $(pair[0]).checked = !!settings[pair[1]]; });
    [['radius', 'radius'], ['followSpeed', 'follow_speed'], ['trailMs', 'trail_ms'], ['glow', 'glow']].forEach(function (pair) { $(pair[0]).value = settings[pair[1]]; });
  }

  /* 载入已有标定：列出之前做过的屏幕标定 */
  var savedList = [], savedPending = false, savedLoaded = false, savedActive = null;
  function renderSaved(active) {
    if (active === savedActive && (savedList.length || savedPending || savedLoaded)) return;
    savedActive = active;
    if (savedPending) return;
    if (savedLoaded && (!active || savedList.some(function (s) { return s.folder === active; }))) return labelSaved();
    savedPending = true;                                     // 新做了一次标定，或者还没列过
    fetch('/api/live/calibrations', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (list) {
      savedList = Array.isArray(list) ? list : [];
    }).catch(function () { savedList = []; }).then(function () { savedPending = false; savedLoaded = true; labelSaved(); });
  }
  function labelSaved() {
    var select = $('savedMappings'); select.innerHTML = '';
    savedList.forEach(function (s) {
      var option = document.createElement('option'); option.value = s.folder;
      var held = s.held_out_median == null ? '没有独立检验点' : '独立检验 ' + Number(s.held_out_median).toFixed(1) + ' 像素';
      option.textContent = s.created + ' · ' + s.fit_points + ' 点' + (s.model_kind === 'quadratic' ? '二阶' : '仿射') + ' · ' + held +
                           (s.folder === savedActive ? '（正在使用）' : '');
      if (s.folder === savedActive) option.selected = true;
      select.appendChild(option);
    });
    $('loadSaved').disabled = !savedList.length;
    set('savedHint', savedList.length ? '眼镜没有挪动过时，可以直接用上次的标定；挪动过就要重新做。' : '还没有做过屏幕标定。');
  }

  /* ---------- 按钮 ---------- */
  function fill(id, list, role) {
    var select = $(id); select.innerHTML = '';                         // 猜作这个用途的设备排在最前，其余的也能选
    list.slice().sort(function (a, b) { return (b.role === role) - (a.role === role); }).forEach(function (c) {
      var option = document.createElement('option'); option.value = c.name;
      option.textContent = c.name + (c.role === role ? '（自动选中）' : ''); select.appendChild(option);
    });
    var preferred = list.filter(function (c) { return c.role === role; })[0];
    if (preferred) select.value = preferred.name;
  }
  function startCapture() {
    post('/api/live/start', { scene: $('sceneCamera').value, eye: $('eyeCamera').value }).then(function (d) {
      if (!d.ok) return toast(d.error || '采集没有启动');
      openStep('screen');
    });
  }
  $('emptyStart').addEventListener('click', function () {
    if (status && status.source_mode && status.source_mode !== 'camera') return startCapture();     // 合成画面、录像回放：没有相机可查
    openStep('camera'); $('checkCameras').focus(); $('checkCameras').click();
  });
  $('checkCameras').addEventListener('click', function () {
    $('checkCameras').disabled = true; set('cameraInfo', '正在列出相机和采集格式，约需几秒…');
    post('/api/cameras/check').then(function (d) {
      $('checkCameras').disabled = false;
      if (!d.ok) { set('cameraInfo', d.error || '检查相机失败'); return toast(d.error || '检查相机失败'); }
      cameras = d.cameras || []; camerasChecked = true;
      fill('sceneCamera', cameras, 'scene');
      fill('eyeCamera', cameras, 'eye');
      $('cameraInfo').innerHTML = cameras.length ? cameras.map(function (c) {
        return '<b>' + escapeHtml(c.name) + '</b> · ' + (c.role === 'scene' ? '场景相机' : c.role === 'eye' ? '眼相机' : '未识别用途') + (c.usb ? ' · USB ' + escapeHtml(c.usb) : '') +
               '<br>采集格式：' + (c.mode ? c.mode.size.join('×') + ' · MJPEG · ' + c.mode.fps + ' 帧/秒' : '没有 MJPEG 格式，用不了') +
               (c.modes.length > 1 ? '<details><summary>全部格式（' + c.modes.length + ' 种）</summary>' + c.modes.map(escapeHtml).join('<br>') + '</details>' : '');
      }).join('<br><br>') : '没有找到视频设备。把眼镜上的两路相机接到电脑，等系统认出后再点“检查相机”。';
      render();
    });
  });
  $('startCapture').addEventListener('click', startCapture);
  $('stopCapture').addEventListener('click', function () {
    if (theatre.mode) leaveTheatre();
    post('/api/live/stop'); openStep('camera');
  });
  $('checkScreen').addEventListener('click', function () { if (status && status.capture.running) enterTheatre('check'); });
  $('startCalibration').addEventListener('click', function () { if (status && status.capture.running) startCalibration(); });
  $('loadMapping').addEventListener('click', function () {          // 展开 or 收起已有标定的列表
    var open = $('savedRow').hidden;
    show('savedRow', open); show('savedHint', open); $('loadMapping').setAttribute('aria-expanded', String(open));
  });
  $('loadSaved').addEventListener('click', function () {
    var folder = $('savedMappings').value;
    post('/api/live/load_mapping', { folder: folder }).then(function (d) { toast(d.ok ? d.message : d.error || '载入失败'); });
  });
  function startPreview() { if (status && status.capture.running) enterTheatre('live'); }
  $('startPreview').addEventListener('click', startPreview);
  $('fullPreview').addEventListener('click', startPreview);
  $('stageRetry').addEventListener('click', function () {
    live.failures = 0;
    if (live.tracker && !live.video) startVideo();
    renderTheatreChrome();
  });

  /* 开关和气泡参数 */
  var settingTimer = 0;
  function pushSettings() { post('/api/live/settings', settings); }
  function settingsChanged() {
    renderTheatreChrome();
    if (settings.readouts && live.frameTime) readouts();
    clearTimeout(settingTimer); settingTimer = setTimeout(pushSettings, 150);
  }
  [['eyeInset', 'eye_inset'], ['readouts', 'readouts']].forEach(function (pair) {
    $(pair[0]).addEventListener('change', function () { settings[pair[1]] = this.checked; settingsChanged(); });
  });
  [['radius', 'radius'], ['followSpeed', 'follow_speed'], ['trailMs', 'trail_ms'], ['glow', 'glow']].forEach(function (pair) {
    $(pair[0]).addEventListener('input', function () { settings[pair[1]] = +this.value; settingsChanged(); });
  });
  $('record').addEventListener('change', function () {
    post('/api/live/settings', { record: this.checked }).then(function (d) { toast(d.message || (d.ok ? '设置已保存。' : d.error || '没有成功')); });
  });

  /* ---------- 离线处理：手机录像进来，三个视频出去。计算都在服务端，这里只发请求、显示进度和结果 ---------- */
  var PICKED_HINT = $('picked').textContent, JOB_IDLE = $('jobDetail').textContent;
  var checked = function (d) { if (!d.ok) toast(d.error || '没有成功，请再试一次。'); };
  function offlineOptions() {
    return { cal_mode: $('calMode').value, card_distance_cm: $('cardDistance').value.trim(), breaks: $('breaks').value.trim(), mapping_path: $('mappingPath').value.trim(),
             objects: $('detectObjects').checked };
  }
  function uploadZip(file) {
    if (!file) return;
    if (!/\.zip$/i.test(file.name)) return toast('这里只收录像的 zip 压缩包。已经解压好的录像，把文件夹路径填在下面。');
    var request = new XMLHttpRequest();
    off.upload = true;
    request.open('POST', '/api/offline/upload?name=' + encodeURIComponent(file.name));
    request.upload.onprogress = function (e) { if (e.lengthComputable) set('picked', '正在上传 ' + file.name + '：' + Math.round(e.loaded / e.total * 100) + '%'); };
    request.onload = request.onerror = function () {
      off.upload = false;
      var answer = {};
      try { answer = JSON.parse(request.responseText); } catch (error) {}
      if (!answer.ok) toast(answer.error || '上传没有成功，请再试一次。');
    };
    request.send(file);
  }
  function openRecording() {
    var path = $('recordingPath').value.trim();
    if (path) post('/api/offline/open', { path: path }).then(checked);
  }
  function renderOffline(o) {
    if (!o) return;
    var busy = o.state === 'working' || o.state === 'rendering', needs = o.needs || {};
    if (!off.upload) set('picked', o.recording ? '已选择 ' + o.recording + (o.source ? '（' + o.source + '）' : '') : PICKED_HINT);
    $('analyze').disabled = !o.recording || busy;                 // 等着回答时也能再点：换了标定方式就从头开始
    show('cancelJob', busy); show('ask', o.state === 'needs_choice');
    if (o.state === 'needs_choice') {
      set('askMessage', needs.message);
      show('askMode', needs.kind === 'calibration_mode'); show('askManifest', needs.kind === 'manifest');
      if (needs.kind === 'manifest' && $('manifestChoice').length !== needs.options.length) {
        $('manifestChoice').innerHTML = needs.options.map(function (m) {
          return '<option value="' + escapeHtml(m.path) + '">' + escapeHtml(m.label + '（' + m.targets + ' 个目标）') + '</option>';
        }).join('');
      }
    }
    Array.prototype.forEach.call($('stages').children, function (item, i) {
      var fraction = o.stages[i], done = fraction >= 1;
      item.className = 'stage' + (done ? ' is-done' : fraction != null && busy ? ' is-running' : '');
      item.querySelector('i').style.transform = 'scaleX(' + (fraction || 0) + ')';
      item.querySelector('b').textContent = done ? '完成' : fraction == null ? (o.state === 'ready' && i === 3 ? '未生成' : '—') : Math.round(fraction * 100) + '%';
    });
    set('jobDetail', o.detail || JOB_IDLE);
    $('jobDetail').classList.toggle('is-bad', o.state === 'failed');
    var ready = o.state === 'ready' || o.state === 'done';
    $('gazeStart').disabled = $('gazeEnd').disabled = $('renderVideos').disabled = $('renderValidation').disabled = !ready;
    // 目标检测叠加视频要有检测结果才生成得了：这次没有做目标检测时，说清楚原因
    $('objectVideo').disabled = !ready || o.objects_state !== 'detected';
    set('objectVideoNote', o.objects_state === 'no_model' ? '这次分析没有做目标检测：models 文件夹里没有检测模型（见 models\\README.md），所以生成不了目标检测叠加视频。指标和其余视频照常。'
      : o.objects_state === 'off' ? '这次分析没有勾选“识别画面里的目标”，没有目标检测的结果，生成不了目标检测叠加视频。勾上后再点一次“分析录像”。'
      : o.objects_state === 'outdated' ? '这次的目标检测结果来自旧版程序（那时输入没有除以 255），不能用，所以没有目标兴趣，也生成不了目标检测叠加视频。重新点一次“分析录像”会重做检测。' : null);
    show('objectVideoNote', o.objects_state === 'no_model' || o.objects_state === 'off' || o.objects_state === 'outdated');
    if (o.result && off.key !== o.output) {                      // 新的一份分析结果：填入建议的任务段起点
      off.key = o.output;
      $('gazeStart').value = o.result.gaze_start == null ? '0' : o.result.gaze_start; $('gazeEnd').value = '';
    }
    var signature = JSON.stringify(o.result) + o.output;
    if (signature !== off.signature) { off.signature = signature; renderOfflineResult(o); }
    if (o.state !== off.state) {                                 // 只在状态变化时提示一次；页面刚打开时看到的状态不提示
      if (off.seen) {
        if (o.state === 'ready') toast('分析完成。确认任务段的起点后生成视频。');
        else if (o.state === 'done') toast(o.result.validation_warning || o.result.object_warning || '视频已生成，可以在“结果”里播放。');
        else if (o.state === 'failed' && o.error) toast(o.error);
      }
      off.state = o.state; off.seen = true;
    }
    renderLog('offLog', o.log || []);
  }
  function renderOfflineResult(o) {
    var r = o.result, c = (r && r.calibration) || {};
    show('resultEmpty', !r); show('resultBody', !!r);
    if (!r) return;
    var px = function (v) { return v == null ? '—' : Number(v).toFixed(1); };
    set('resultHead', '录像 ' + o.recording + ' · 时长 ' + r.duration_s + ' 秒 · ' + (c.method_zh || '') + (o.manifest ? ' · 清单 ' + o.manifest : ''));
    set('accInSample', px(c.in_sample)); set('accCross', px(c.cross_validated)); set('accHeld', px(c.held_out));
    $('accuracyNote').textContent = '三个数字都是误差的中位数，单位是场景画面的像素。' + (c.note || '');
    $('videos').innerHTML = (r.videos || []).map(function (v) {
      var meta = [v.size ? v.size.join(' × ') : '', v.seconds != null ? v.seconds + ' 秒' : '', (v.bytes / 1048576).toFixed(1) + ' MB'].filter(Boolean).join(' · ');
      return '<li>' + (v.still ? '<img src="' + v.still + '" alt="">' : '') + '<div><span class="name">' + escapeHtml(v.name) + '</span><span class="meta">' + meta + '</span>' +
             '<div class="actions">' + (v.playable ? '<button type="button" class="btn" data-play="' + v.key + '">播放</button>' : '') +
             (v.key === 'validation' ? '<button type="button" class="btn" id="openValidation">打开文件</button>' : '') +
             '<a class="btn" href="' + v.url + '" download="' + escapeHtml(v.name) + '">保存</a></div></div></li>';
    }).join('');
    var metrics = r.metrics, figures = $('metricsFigures');
    show('exportExcel', !!(metrics && metrics.excel));
    if (metrics) {
      var items = [['时长', metrics.duration_s, ' 秒'], ['注视', metrics.fixations, ' 次'], ['平均注视时长', metrics.mean_fixation_ms, ' 毫秒'],
                   ['注视时间占比', metrics.fix_time_share == null ? null : Math.round(metrics.fix_time_share * 100) + '%', ''],
                   ['扫视', metrics.saccades, ' 次'], ['平均扫视幅度', metrics.mean_saccade_px, ' 像素'],
                   ['不可观测间隔', metrics.gaps, ' 段'],
                   ['眨眼率（疑似）', metrics.blinks_per_minute, ' 次/分'],
                   ['注视有效率', metrics.gaze_valid_rate == null ? null : Math.round(metrics.gaze_valid_rate * 100) + '%', ''],
                   ['瞳孔大小', metrics.pupil_mean_px, ' 像素']];
      figures.innerHTML = items.map(function (item) {
        return '<div class="figure"><span class="value">' + (item[1] == null ? '—' : item[1]) + (item[2] ? '<small>' + item[2] + '</small>' : '') +
               '</span><span class="label">' + item[0] + '</span></div>';
      }).join('');
      var range = metrics.range || [];
      $('metricsNote').textContent = '任务段 ' + range[0] + '–' + range[1] + ' 秒。指标的口径和完整列表在“数据大屏”里；改了任务段再点“生成视频”，指标会按新范围重算。' +
        (metrics.excel ? ' 点“导出 Excel”得到每一个眼帧的眼动数据和各项指标（同一个文件在 metrics 文件夹里，名为 眼动数据.xlsx）。' : '') +
        (metrics.objects && metrics.objects.seen ? ' 检出目标 ' + metrics.objects.seen + ' 个，被注视过 ' + metrics.objects.looked + ' 个。' : '') +
        (metrics.objects_ignored ? ' ' + metrics.objects_ignored : '');
    } else {
      figures.innerHTML = '';
      $('metricsNote').textContent = '这次分析没有眼动指标（旧的结果）。重新点一次“分析录像”即可。';
    }
    var openValidation = $('openValidation');
    if (openValidation) openValidation.addEventListener('click', function () { post('/api/offline/open-validation', {}).then(checked); });
    var warnings = [r.validation_warning, r.object_warning].filter(Boolean);
    set('outputNote', warnings.length ? warnings.join(' ') : (o.output ? '文件在项目目录 outputs\\' + o.output + ' 文件夹里：' + (r.videos ? '视频在 videos 文件夹里，web 子目录用于浏览器播放。'
                                      : '眼动检测结果在 eye 里，标定结果在 mapping 里。') : ''));
  }
  function playVideo(video) {
    var dialog = $('playerDialog'), element = $('playerVideo');
    set('playerTitle', video.name);
    element.src = video.url;
    if (dialog.showModal) dialog.showModal(); else dialog.setAttribute('open', '');
    var playing = element.play();
    if (playing && playing.catch) playing.catch(function () {});
  }
  $('playerClose').addEventListener('click', function () { $('playerDialog').close(); });
  $('playerDialog').addEventListener('close', function () {        // 关闭按钮和 Esc 都会走到这里
    $('playerVideo').pause(); $('playerVideo').removeAttribute('src'); $('playerVideo').load();
  });
  $('videos').addEventListener('click', function (e) {
    var button = e.target.closest('[data-play]');
    if (!button || !status) return;
    var video = ((status.offline.result || {}).videos || []).filter(function (v) { return v.key === button.getAttribute('data-play'); })[0];
    if (video) playVideo(video);
  });

  $('drop').addEventListener('click', function () { $('zipInput').click(); });
  $('zipInput').addEventListener('change', function () { uploadZip(this.files[0]); this.value = ''; });
  $('drop').addEventListener('dragover', function (e) { e.preventDefault(); $('drop').classList.add('is-over'); });
  $('drop').addEventListener('dragleave', function () { $('drop').classList.remove('is-over'); });
  $('drop').addEventListener('drop', function (e) { e.preventDefault(); $('drop').classList.remove('is-over'); uploadZip(e.dataTransfer.files[0]); });
  $('openPath').addEventListener('click', openRecording);
  $('recordingPath').addEventListener('keydown', function (e) { if (e.key === 'Enter') openRecording(); });
  $('analyze').addEventListener('click', function () { post('/api/offline/analyze', { options: offlineOptions() }).then(checked); });
  $('cancelJob').addEventListener('click', function () { post('/api/offline/cancel'); });
  $('answerCard').addEventListener('click', function () { post('/api/offline/answer', { value: 'card' }).then(checked); });
  $('answerSlides').addEventListener('click', function () { post('/api/offline/answer', { value: 'slides' }).then(checked); });
  $('answerManifest').addEventListener('click', function () { post('/api/offline/answer', { value: $('manifestChoice').value }).then(checked); });
  $('renderVideos').addEventListener('click', function () {
    post('/api/offline/render', { start: $('gazeStart').value.trim(), end: $('gazeEnd').value.trim(), validation: $('renderValidation').checked,
                                  objects_video: $('objectVideo').checked }).then(checked);
  });
  $('openDashboard').addEventListener('click', function () { post('/api/offline/open-dashboard', {}).then(checked); });
  $('gotoDashboard').addEventListener('click', function () { switchView('dashboard'); });

  /* ---------- 启动 ---------- */
  var events = new EventSource('/api/events');
  events.addEventListener('status', function (e) {
    status = JSON.parse(e.data); render();
    if (theatre.mode === 'check') drawCheckSlide();
    syncStreams();
  });
  events.onerror = function () { $('conn').className = 'conn is-bad'; set('connText', '服务断开'); };
  fetch('/api/status', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (s) {
    status = s; render(); syncStreams();
  }).catch(function () {
    $('conn').className = 'conn is-bad'; set('connText', '没有连上服务');
    toast('连不上本地服务。请双击项目目录里的启动文件，不要直接打开这个网页。');
  });
  setInterval(function () { clock.ping(); }, 2000); clock.ping();
  requestAnimationFrame(loop);
})();
