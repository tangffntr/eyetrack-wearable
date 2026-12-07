/* 控制台页面：两个标签。「离线处理」在预览里只演示流程；「现场实时预览」通过预览服务操作显示页面。 */
(function () {
  'use strict';
  var GP = window.GazePreview;
  function $(id) { return document.getElementById(id); }
  function all(selector) { return Array.prototype.slice.call(document.querySelectorAll(selector)); }
  function post(path, body) {
    return fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}), cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .catch(function () { return { ok: false, error: '连不上预览服务' }; });
  }
  function set(id, value) { $(id).textContent = value; }
  function show(id, visible) { $(id).classList.toggle('hidden', !visible); }
  function escapeHtml(text) { return String(text).replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); }

  var toastTimer = 0;
  function toast(message, info) {
    var box = $('toast'); box.textContent = message; box.classList.toggle('info', !!info); show('toast', true);
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { show('toast', false); }, 4500);
  }

  /* 标签页 */
  all('.tabs button').forEach(function (button) {
    button.addEventListener('click', function () {
      document.body.setAttribute('data-tab', button.getAttribute('data-tab'));
      all('.tabs button').forEach(function (b) { b.classList.toggle('active', b === button); });
      syncStreams();
    });
  });

  /* ---------- 离线处理：只演示流程，不读取文件 ---------- */
  var drop = $('drop');
  function pick() {
    set('picked', '已选择：UVC-dual-1796533539296.zip（示例。预览版不读取文件）');
  }
  drop.addEventListener('click', pick);
  drop.addEventListener('dragover', function (e) { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', function () { drop.classList.remove('over'); });
  drop.addEventListener('drop', function (e) { e.preventDefault(); drop.classList.remove('over'); pick(); });

  var STEPS = [
    { seconds: 2, detail: '抽 60 帧场景画面：找到标定卡片 → 按卡片标定处理' },
    { seconds: 7, detail: '逐帧检测瞳孔并运行三维眼模型：7616 个眼帧' },
    { seconds: 4, detail: '卡片停留段与瞳孔位置配对，拟合映射，写准确度报告' },
    { seconds: 9, detail: '任务段 38.7 秒到结尾，共 694 帧，出三个视频' }
  ];
  var job = { timer: 0 };
  function runSteps(from, to, done) {
    var i = from, start = performance.now(), seconds = STEPS[i].seconds, items = $('steps').children;
    function begin() {
      items[i].className = 'running'; items[i].querySelector('small').textContent = '0%'; set('jobDetail', STEPS[i].detail);
    }
    $('analyze').disabled = true; $('renderVideos').disabled = true; set('jobState', '处理中');
    for (var n = 0; n < items.length; n++) if (items[n].className !== 'done') items[n].className = '';
    clearInterval(job.timer); begin();
    job.timer = setInterval(function () {
      var p = Math.min(1, (performance.now() - start) / 1000 / seconds);
      $('jobBar').style.width = ((i + p) / STEPS.length * 100).toFixed(1) + '%';
      items[i].querySelector('small').textContent = Math.round(p * 100) + '%';
      if (p < 1) return;
      items[i].className = 'done'; items[i].querySelector('small').textContent = '完成';
      i += 1;
      if (i >= to) {
        clearInterval(job.timer); $('jobBar').style.width = (to / STEPS.length * 100) + '%';
        set('jobState', to >= STEPS.length ? '全部完成' : '分析完成'); done();
        return;
      }
      start = performance.now(); seconds = STEPS[i].seconds; begin();
    }, 120);
  }
  $('analyze').addEventListener('click', function () {
    pick();
    runSteps(0, 3, function () {
      $('gazeStart').disabled = false; $('gazeEnd').disabled = false; $('gazeStart').value = '38.7';
      $('renderVideos').disabled = false; show('accuracy', true);
      set('accInSample', '21.2'); set('accCross', '36.8'); set('accHeld', '—');
      set('accuracyNote', '示例数字，取自这次录像的卡片标定报告。单位是场景画面的像素；这次录制没有离拟合点足够远的独立检验停留段，所以该项为“—”。');
      toast('分析完成（示例）', true);
    });
  });
  $('renderVideos').addEventListener('click', function () {
    runSteps(3, 4, function () {
      set('jobDetail', '输出目录：outputs\\console-<时间>-UVC-dual-1796533539296\\videos\\（示例）');
      toast('三个视频已生成（示例）', true);
    });
  });

  /* ---------- 现场实时预览 ---------- */
  var MODE_ZH = { idle: '待机', check: '检查屏幕', calibrate: '标定中', overlay: '实时预览' };
  var STATUS_ZH = { mapped_in_support: '标定范围内', extrapolated: '外推', out_of_scene: '出画', low_confidence: '置信度低',
                    implausible_axes: '瞳孔大小异常', invalid_ellipse: '没有检出瞳孔', nonfinite_detection: '检测结果无效',
                    center_out_of_frame: '瞳孔出画' };
  var SUGGEST_PX = 40;   // 独立检验误差中位数超过这个值时建议重新标定；经验值，没有验证过
  var status = null, tracker = null, video = null, gaze = null, mini = null, camerasChecked = false;
  var stats = { frames: 0, fpsAt: performance.now(), fps: 0, drawFrames: 0, drawAt: performance.now(), drawFps: 0,
                frameTime: 0, lastNow: performance.now() };
  var clock = new GP.Clock();
  try { mini = new GP.Renderer($('mini')); } catch (error) { set('miniError', error.message); }

  function settings() { return (status && status.settings) || GP.BUBBLE; }
  function liveTab() { return document.body.getAttribute('data-tab') === 'live'; }

  /* 小窗里的实时画面：采集在运行、且这个标签页看得见的时候才拉取视频流。 */
  function startVideo() {
    stats.frames = 0; stats.fpsAt = performance.now(); stats.frameTime = 0;
    var stream = GP.readMultipart('/stream/scene', function (bytes, stamp) {
      stats.frameTime = stamp; stats.frames++;
      createImageBitmap(new Blob([bytes], { type: 'image/jpeg' })).then(function (bitmap) {
        if (video === stream && mini) mini.setFrame(bitmap); else bitmap.close();
      }).catch(function () {});
    }, function () {                      // 连接断了：只要还在采集，半秒后重连
      if (video === stream) video = null;
      setTimeout(function () { if (tracker && !video) startVideo(); }, 500);
    });
    video = stream;
  }
  function startGaze() {
    var source = new EventSource('/stream/gaze');      // 断开后浏览器会自己重连
    source.addEventListener('gaze', function (e) {
      var samples;
      try { samples = JSON.parse(e.data); } catch (error) { return; }
      if (tracker) tracker.push(samples, performance.now());
    });
    gaze = source;
  }
  function syncStreams() {
    var want = !!(status && status.capture.running) && liveTab() && !document.hidden;
    if (want && !tracker && mini) {
      tracker = new GP.Tracker(settings()); startVideo(); startGaze();
      $('eyeThumb').setAttribute('src', '/stream/eye');
    } else if (!want && tracker) {
      if (video) { video.stop(); video = null; }
      if (gaze) { gaze.close(); gaze = null; }
      $('eyeThumb').removeAttribute('src');
      tracker = null; mini.setFrame(null); stats.frameTime = 0;
      ['sceneFps', 'validRate', 'latency', 'gazeStatus'].forEach(function (id) { set(id, '—'); });
    }
  }
  document.addEventListener('visibilitychange', syncStreams);

  function updateReadouts() {
    set('sceneFps', stats.fps.toFixed(1));
    set('drawFps', stats.drawFps.toFixed(1));
    set('validRate', tracker && tracker.total ? Math.round(tracker.valid / tracker.total * 100) + '%' : '—');
    set('gazeStatus', tracker ? (STATUS_ZH[tracker.lastStatus] || tracker.lastStatus) : '—');
    set('latency', stats.frameTime ? String(Math.max(0, Math.round(clock.now() - stats.frameTime))) : '—');
  }

  function loop(now) {
    var dt = Math.min(0.05, Math.max(0.001, (now - stats.lastNow) / 1000));
    stats.lastNow = now;
    var view = { trail: null, opacity: 0, clock: 0, motion: 0 };
    if (tracker) { tracker.settings = settings(); view = tracker.frame(dt, now); }
    if (mini) mini.draw(view, settings());
    stats.drawFrames++;
    if (now - stats.drawAt >= 500) {
      stats.drawFps = stats.drawFrames * 1000 / (now - stats.drawAt); stats.drawFrames = 0; stats.drawAt = now;
      if (tracker) { stats.fps = stats.frames * 1000 / (now - stats.fpsAt); stats.frames = 0; stats.fpsAt = now; updateReadouts(); }
    }
    requestAnimationFrame(loop);
  }

  /* 把服务端状态画到页面上 */
  var lastResult = '', lastFailure = '';
  function tile(value, label) {
    return '<div class="stat' + (value == null ? '' : ' accent') + '"><b>' + (value == null ? '—' : value) + '</b><span>' + label + '</span></div>';
  }
  function renderResult(r) {
    var purpose = { fit: '拟合', validation_unseen: '独立检验' }, loo = r.cross_validated_by_target || {};
    var rows = r.rows.map(function (row) {
      var cross = row.used_for_fit && loo[row.target_id] != null ? loo[row.target_id].toFixed(1) : '—';
      var note = row.role === 'fit' && !row.used_for_fit ? '（不稳定，未参与拟合）' : '';
      return '<tr><td>' + escapeHtml(row.target_id) + '</td><td>' + purpose[row.role] + note + '</td><td class="num">' + cross +
             '</td><td class="num">' + row.center_error_px.toFixed(1) + '</td></tr>';
    }).join('');
    var held = r.held_out.median_px, good = held != null && held <= SUGGEST_PX;
    var advice = held == null ? '这次没有独立检验点，无法给出建议。'
      : good ? '建议：可以开始实时预览。'
             : '建议重新标定：独立检验点的偏差偏大。摘下眼镜重新戴好，正对显示器坐稳后再试一次。';
    var percent = function (v) { return Math.round(v * 100) + '%'; };
    $('calResult').innerHTML =
      '<div class="stats">' + tile(r.in_sample.median_px, '拟合点误差　中位数（像素）') + tile(r.cross_validated.median_px, '留一交叉验证　中位数（像素）') +
      tile(held, '独立检验点误差　中位数（像素）') + '</div>' +
      '<div class="muted">最大值：拟合点 ' + (r.in_sample.max_px || '—') + ' · 留一 ' + (r.cross_validated.max_px || '—') + ' · 独立检验 ' + (r.held_out.max_px || '—') +
      ' 像素。标定覆盖场景画面的 ' + percent(r.coverage[0]) + ' × ' + percent(r.coverage[1]) + '（宽 × 高）。</div>' +
      '<p class="' + (good ? 'ok-text' : 'warn-text') + '" style="margin:8px 0">' + advice + '</p>' +
      '<table><thead><tr><th>目标</th><th>用途</th><th>留一交叉验证（像素）</th><th>中心偏差（像素）</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<div class="muted" style="margin-top:8px">' + escapeHtml(r.source) + '。数字只对显示器所在的距离有效。</div>';
  }
  function syncControls(s) {
    var map = { radius: 'radius', follow_speed: 'followSpeed', trail_ms: 'trailMs', glow: 'glow', eye_inset: 'eyeInset', readouts: 'readouts' };
    for (var key in map) {
      var control = $(map[key]);
      if (document.activeElement === control) continue;      // 正在拖动的滑块不去动它
      if (typeof s[key] === 'boolean') control.checked = s[key]; else control.value = s[key];
    }
  }
  function render() {
    if (!status) return;
    var s = status, running = s.capture.running, c = s.calibration, p = c.progress;
    set('recordingName', s.preview.recording);
    set('serverBadge', '前端预览 · 服务已连接'); $('serverBadge').classList.add('ok');
    syncControls(s.settings);
    show('startCapture', !running); show('stopPreview', s.display.mode === 'overlay');
    $('startCapture').disabled = !camerasChecked;
    set('captureState', running ? '采集中' : '采集没有启动');
    set('displayState', s.display.connected ? '显示窗口已打开 · ' + MODE_ZH[s.display.mode] : '显示窗口没有打开');
    var ready = running && s.display.connected;
    ['checkScreen', 'startCalibration', 'loadMapping', 'startPreview'].forEach(function (id) { $(id).disabled = !ready; });
    set('eyeFps', running ? s.capture.eye_fps.toFixed(1) : '—');
    set('calState', { done: '已标定', running: '标定中', failed: '标定中止' }[c.state] || '还没有标定');
    show('calProgress', c.state === 'running'); show('calResult', !!c.result);
    if (c.state === 'running' && p) {
      $('calBar').style.width = Math.min(100, p.elapsed_s / p.total_s * 100).toFixed(1) + '%';
      set('calProgressText', '正在显示第 ' + Math.min(p.shown + 1, p.total) + ' / ' + p.total + ' 个目标 · 已用 ' + p.elapsed_s + ' / ' + p.total_s + ' 秒');
    }
    if (c.result && JSON.stringify(c.result) !== lastResult) { lastResult = JSON.stringify(c.result); renderResult(c.result); }
    if (c.state === 'failed' && c.message !== lastFailure) { lastFailure = c.message; set('screenCheck', c.message || '标定中止'); toast(c.message || '标定中止'); }
    $('log').innerHTML = s.log.slice().reverse().map(function (line) { return '<li>' + escapeHtml(line) + '</li>'; }).join('');   // 最新的在前
  }

  /* 按钮 */
  function fill(id, cameras) {
    var select = $(id); select.innerHTML = '';
    cameras.forEach(function (c) {
      var option = document.createElement('option'); option.textContent = c.name + (c.example ? '（示例）' : ''); select.appendChild(option);
    });
  }
  $('checkCameras').addEventListener('click', function () {
    post('/api/cameras/check').then(function (d) {
      if (!d.ok) return toast(d.error || '检查相机失败');
      camerasChecked = true; $('startCapture').disabled = false;
      var scene = d.cameras.filter(function (c) { return c.role === 'scene'; }), eye = d.cameras.filter(function (c) { return c.role === 'eye'; });
      fill('sceneCamera', scene); fill('eyeCamera', eye);
      $('cameraInfo').innerHTML = d.cameras.map(function (c) {
        return '<b>' + escapeHtml(c.name) + '</b>（USB ' + escapeHtml(c.usb) + '，' + (c.role === 'scene' ? '场景相机' : '眼相机') + '，示例）：' +
               c.modes.map(escapeHtml).join('；');
      }).join('<br>');
    });
  });
  $('startCapture').addEventListener('click', function () { post('/api/live/start').then(function (d) { if (!d.ok) toast(d.error); }); });
  $('stopCapture').addEventListener('click', function () { post('/api/live/stop').then(function (d) { if (!d.ok) toast(d.error); }); });
  $('openDisplay').addEventListener('click', function () {
    // 另一个主机名：浏览器对同一主机最多同时保持 6 个连接，控制台和显示页面分开算。
    var host = location.hostname === 'localhost' ? '127.0.0.1' : 'localhost';
    var page = window.open('http://' + host + ':' + location.port + '/display', 'gaze-display');
    if (!page) return toast('浏览器拦截了弹出窗口。请允许这个地址弹出窗口，再点一次。');
    toast('显示窗口已打开。把它拖到外接显示器，按 F11 全屏。', true);
  });
  $('checkScreen').addEventListener('click', function () {
    post('/api/live/display', { mode: 'check' }).then(function (d) {
      if (!d.ok) return toast(d.error);
      set('screenCheck', '显示窗口里出现了标定背景和中心目标。示例读数：屏幕已识别 · 四角标记 4/4 · 目标分数 0.82 · 屏幕占场景画面约 41% × 38%。' +
                         '正式版显示的是从场景画面里实际检测到的结果。');
    });
  });
  $('startCalibration').addEventListener('click', function () {
    post('/api/live/calibrate').then(function (d) { if (!d.ok) toast(d.error || '标定没有开始'); });
  });
  $('loadMapping').addEventListener('click', function () {
    post('/api/live/load_mapping').then(function (d) { if (d.ok) toast('已载入已有标定（示例）。正式版在这里选择 mapping.json。', true); else toast(d.error); });
  });
  $('startPreview').addEventListener('click', function () {
    post('/api/live/display', { mode: 'overlay' }).then(function (d) { if (!d.ok) toast(d.error); });
  });
  $('stopPreview').addEventListener('click', function () {
    post('/api/live/display', { mode: 'idle' }).then(function (d) { if (!d.ok) toast(d.error); });
  });
  $('record').addEventListener('change', function () {
    post('/api/live/record', { on: this.checked }).then(function (d) { if (!d.ok) toast(d.error); });
    if (this.checked) toast('预览版不保存录像。正式版会存到 recordings\\Live-dual-<时间>\\，格式与手机录像相同，可以拖进“离线处理”重新出片。', true);
  });

  var settingTimer = 0;
  function pushSettings() {
    post('/api/live/settings', { radius: +$('radius').value, follow_speed: +$('followSpeed').value, trail_ms: +$('trailMs').value, glow: +$('glow').value,
                                 eye_inset: $('eyeInset').checked, readouts: $('readouts').checked });
  }
  ['radius', 'followSpeed', 'trailMs', 'glow', 'eyeInset', 'readouts'].forEach(function (id) {
    $(id).addEventListener('input', function () { clearTimeout(settingTimer); settingTimer = setTimeout(pushSettings, 150); });
  });

  /* 状态推送与启动 */
  var events = new EventSource('/api/events');
  events.addEventListener('status', function (e) { status = JSON.parse(e.data); render(); syncStreams(); });
  events.onerror = function () { set('serverBadge', '前端预览 · 服务断开'); $('serverBadge').classList.remove('ok'); };
  fetch('/api/status', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (s) {
    status = s; render(); syncStreams();
  }).catch(function () {
    set('serverBadge', '前端预览 · 没有连上服务');
    toast('连不上预览服务。请双击项目目录里的“前端预览.bat”启动，不要直接打开这个网页文件。');
  });
  setInterval(function () { clock.ping(); }, 2000); clock.ping();
  requestAnimationFrame(loop);
})();
