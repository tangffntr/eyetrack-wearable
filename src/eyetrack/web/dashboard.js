/* 数据大屏：把 dashboard.json 画成一页图。控制台的“数据大屏”视图和独立打开的 数据大屏.html 都用这段代码。
   控制台里由 app.js 调 Dashboard.render(容器, 数据, {api:true})；独立文件里 window.DASHBOARD_DATA 已带数据。 */
(function () {
  'use strict';
  var SVG = 'http://www.w3.org/2000/svg';
  var TAU = Math.PI * 2;

  function el(tag, attrs, parent) {
    var node = document.createElement(tag);
    if (attrs) for (var key in attrs) {
      if (key === 'text') node.textContent = attrs[key];
      else if (key === 'class') node.className = attrs[key];
      else node.setAttribute(key, attrs[key]);
    }
    if (parent) parent.appendChild(node);
    return node;
  }
  function svg(tag, attrs, parent) {
    var node = document.createElementNS(SVG, tag);
    if (attrs) for (var key in attrs) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }
  function esc(text) {
    return String(text == null ? '' : text).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }
  function px(value, digits) { return value == null ? '—' : Number(value).toFixed(digits == null ? 1 : digits); }
  function pct(value) { return value == null ? '—' : Math.round(value * 100) + '%'; }
  function gradeName(level) { return { ok: '好', mid: '一般', bad: '差' }[level] || ''; }

  function Dashboard(root, data, options) {
    this.root = root; this.data = data; this.options = options || {};
    this.selected = null;
  }

  Dashboard.prototype.draw = function () {
    var d = this.data, root = this.root;
    root.classList.add('dash');
    var wrap = el('div', { class: 'wrap' }, root);
    this.status = el('div', { class: 'status' }, wrap);
    this.drawHead(wrap);
    this.drawHeadline(wrap);
    this.drawMain(wrap);
    this.drawQuality(wrap);
    if (d.objects) this.drawObjects(wrap);
    this.drawTable(wrap);
    this.drawSensitivity(wrap);
    this.drawFoot(wrap);
  };

  Dashboard.prototype.drawHead = function (wrap) {
    var d = this.data, head = el('div', { class: 'head' }, wrap);
    el('h2', { text: '数据大屏' }, head);
    var range = d.meta.range_s;
    el('span', { class: 'sub', text: esc(d.recording || '') + ' · 任务段 ' + range[0] + '–' + range[1] + ' 秒（' + d.meta.duration_s + ' 秒）' }, head);
    var cal = d.meta.calibration || {};
    el('span', { class: 'sub', text: (cal.method_zh || '') + (cal.fit_points ? ' ' + cal.fit_points + ' 点拟合' : '') +
      ' · 误差中位数 拟合 ' + px(cal.in_sample) + ' / 留一 ' + px(cal.cross_validated) + ' / 独立检验 ' + px(cal.held_out) + ' 像素' }, head);
    el('span', { class: 'sub', text: '分析时间 ' + esc(d.generated) }, head);
    var actions = el('div', { class: 'actions' }, head);
    if (this.options.api) {
      el('label', { class: 'sub', text: '起点（秒） ' }, actions).appendChild(el('input', { type: 'number', step: '0.1', min: '0', id: 'dashStart', value: range[0] }));
      el('label', { class: 'sub', text: ' 终点（秒，留空到结尾） ' }, actions).appendChild(el('input', { type: 'number', step: '0.1', min: '0', id: 'dashEnd', placeholder: '到结尾' }));
      this.recalcButton = el('button', { class: 'btn primary', text: '重新计算', type: 'button' }, actions);
      var self = this;
      this.recalcButton.addEventListener('click', function () { self.recalculate(); });
    }
    el('button', { class: 'btn', text: '打印 / 另存 PDF', type: 'button', onclick: 'window.print()' }, actions);
    // 导出 Excel：控制台里从服务下载（范围和这份大屏一致）；单独打开的页面没有服务，只说明文件在哪里
    if (d.excel && this.options.api) {
      var link = el('a', { class: 'btn', href: '/api/offline/export', download: d.excel, title: '逐帧眼动数据和各项指标，范围和这份大屏一致' }, actions);
      link.textContent = '导出 Excel';
    }
  };

  Dashboard.prototype.drawHeadline = function (wrap) {
    var h = this.data.headline, figures = el('div', { class: 'figures' }, wrap);
    function figure(value, unit, label) {
      var box = el('div', { class: 'figure' }, figures);
      var line = el('span', { class: 'value' }, box);
      line.textContent = value == null ? '—' : value;
      if (unit) el('small', { text: unit }, line);
      el('span', { class: 'label', text: label }, box);
      return box;
    }
    figure(h.duration_s, ' 秒', '任务段时长');
    figure(h.fixations, ' 次', '注视次数');
    figure(h.mean_fixation_ms, ' 毫秒', '平均注视时长');
    figure(h.fix_time_share == null ? null : Math.round(h.fix_time_share * 100) + '%', '', '注视时间占比');
    figure(h.saccades, ' 次', '扫视次数');
    figure(h.mean_saccade_px, ' 像素', '平均扫视幅度');
    figure(h.blinks_per_minute, ' 次/分', '眨眼率（疑似）');
    figure(h.gaze_valid_rate == null ? null : Math.round(h.gaze_valid_rate * 100) + '%', '', '注视有效率');
    figure(h.pupil_mean_px, ' 像素', '瞳孔大小（长轴）');
  };

  Dashboard.prototype.drawMain = function (wrap) {
    var d = this.data, grid = el('div', { class: 'grid3' }, wrap);
    this.drawMap(grid);
    this.drawTimeline(grid);
    this.drawDistributions(grid);
  };

  Dashboard.prototype.drawMap = function (grid) {
    var self = this, d = this.data;
    var panel = el('div', { class: 'panel' }, grid);
    var head = el('h3', {}, panel);
    el('span', { text: '注视落点与轨迹' }, head);
    el('span', { class: 'note', text: '点一个点看它在时间轴和表里的位置' }, head);
    var seg = el('div', { class: 'seg' }, head);
    this.mapImage = el('img', { alt: '任务段中间的场景帧', src: d.images.heatmap }, panel);
    var mapBox = el('div', { class: 'map' }, panel);
    mapBox.appendChild(this.mapImage);
    var overlay = svg('svg', { viewBox: '0 0 1920 1080', 'preserveAspectRatio': 'none' }, mapBox);
    var showHeat = true;
    var heatButton = el('button', { class: 'is-on', text: '热力图', type: 'button' }, seg);
    var plainButton = el('button', { text: '场景', type: 'button' }, seg);
    function toggle(on) {
      showHeat = on;
      self.mapImage.src = on ? d.images.heatmap : d.images.scene;
      heatButton.className = on ? 'is-on' : ''; plainButton.className = on ? '' : 'is-on';
    }
    heatButton.addEventListener('click', function () { toggle(true); });
    plainButton.addEventListener('click', function () { toggle(false); });
    this.mapDots = {};
    var fixations = d.fixations.filter(function (f) { return !f.blink_like; });
    fixations.forEach(function (f) {
      var dot = svg('g', { 'data-id': f.id }, overlay);
      svg('circle', { cx: f.x, cy: f.y, r: 16, fill: 'rgba(255,209,102,.25)', stroke: '#ffd166', 'stroke-width': 3 }, dot);
      var label = svg('text', { x: f.x + 20, y: f.y + 5, fill: '#ffffff' }, dot);
      label.textContent = f.id;
      label.setAttribute('style', 'paint-order: stroke; stroke: rgba(0,0,0,.7); stroke-width: 3px;');
      dot.addEventListener('click', function () { self.select(f.id); });
      self.mapDots[f.id] = dot;
    });
    this.mapOverlay = overlay;
  };

  Dashboard.prototype.drawTimeline = function (grid) {
    var self = this, d = this.data, panel = el('div', { class: 'panel timeline' }, grid);
    el('h3', { text: '时间轴' }, panel);
    var W = 1000, ROW = 26, t0 = d.meta.range_s[0], t1 = d.meta.range_s[1], span = Math.max(t1 - t0, 1e-6);
    var rows = 6, height = rows * ROW + 26;
    var chart = svg('svg', { viewBox: '0 0 ' + W + ' ' + height }, panel);
    var scale = svg('g', {}, chart);
    function x(t) { return (t - t0) / span * W; }
    this.timelineX = x;
    this.timelineSpans = svg('g', {}, chart);
    function bandRect(y, a, b, colour) {
      if (b <= a) return null;
      return svg('rect', { x: x(a), y: y, width: Math.max(1, x(b) - x(a)), height: ROW - 8, fill: colour, rx: 2 }, self.timelineSpans);
    }
    // 有效样本：一小格一格铺出来，空档就是没有可用注视点的地方
    var tl = d.timeline;
    for (var i = 0; i < tl.valid_t.length; i++) {
      if (!tl.valid[i]) continue;
      var next = i + 1 < tl.valid_t.length ? tl.valid_t[i + 1] : tl.valid_t[i] + span / Math.max(tl.valid_t.length, 1);
      svg('rect', { x: x(tl.valid_t[i]), y: 4, width: Math.max(.8, x(next) - x(tl.valid_t[i])), height: ROW - 12,
                    fill: '#6ea8dc', opacity: .85 }, self.timelineSpans);
    }
    var rowsY = { fix: ROW * 1, sac: ROW * 2, blink: ROW * 3 };
    d.fixations.filter(function (f) { return !f.blink_like; }).forEach(function (f) {
      var rect = bandRect(rowsY.fix, f.start, f.end, '#59a14f');
      if (rect) {
        rect.setAttribute('data-id', f.id); rect.style.cursor = 'pointer';
        rect.addEventListener('click', function () { self.select(f.id); });
        self.timelineSpans.appendChild(rect);
      }
    });
    (d.gaps || []).forEach(function (g) { bandRect(rowsY.sac, g[0], g[1], '#a08c74'); });      // not a saccade: the way is not in the data
    d.saccades.forEach(function (s) { bandRect(rowsY.sac, s[0], s[1], '#f28e2b'); });
    var colours = { blink: '#e15759', loss: '#9c9c9c', no_eyes: '#b04a4a' };
    d.stretches.forEach(function (s) { bandRect(rowsY.blink, s[0], s[1], colours[s[2]] || '#999'); });
    // 瞳孔曲线
    var pupilRow = ROW * 4, top = pupilRow + 4, bottom = pupilRow + ROW - 2;
    var values = tl.pupil.filter(function (v) { return v != null; });
    var lo = Math.min.apply(null, values.length ? values : [0]), hi = Math.max.apply(null, values.length ? values : [1]);
    if (hi - lo < 1) hi = lo + 1;
    var path = '', started = false;
    for (i = 0; i < tl.pupil_t.length; i++) {
      var v = tl.pupil[i];
      if (v == null) { started = false; continue; }
      path += (started ? 'L' : 'M') + x(tl.pupil_t[i]).toFixed(1) + ' ' + (bottom - (v - lo) / (hi - lo) * (ROW - 6)).toFixed(1);
      started = true;
    }
    svg('path', { d: path || 'M0 0', stroke: '#6ea8dc', 'stroke-width': 1.4, fill: 'none' }, this.timelineSpans);
    // 时间刻度
    for (var tick = 0; tick <= 5; tick++) {
      var t = t0 + span * tick / 5, label = svg('text', { x: x(t), y: height - 6, fill: '#a6a6a6', 'text-anchor': tick === 0 ? 'start' : tick === 5 ? 'end' : 'middle' }, scale);
      label.textContent = t.toFixed(1) + ' s';
    }
    var legend = el('div', { class: 'legend' }, panel);
    [['#6ea8dc', '有效注视点'], ['#59a14f', '注视'], ['#f28e2b', '扫视'], ['#a08c74', '不可观测间隔'], ['#e15759', '眨眼（疑似）'], ['#9c9c9c', '信号丢失'], ['#b04a4a', '未见眼睛']].forEach(function (item) {
      var line = el('span', {}, legend);
      el('i', { style: 'background:' + item[0] }, line);
      line.appendChild(document.createTextNode(item[1]));
    });
    el('div', { class: 'note', text: '第三行里，两个注视之间不算扫视的间隔（眨眼、低头、出画，眼睛怎么动的不在数据里）画成灰色。第四行里瞳孔消失 0.4–2 秒按信号丢失画，更长的按未见眼睛画。' }, panel);
  };

  Dashboard.prototype.drawDistributions = function (grid) {
    var d = this.data, panel = el('div', { class: 'panel ministack' }, grid);
    el('h3', { text: '分布' }, panel);
    function histogram(title, values, unit) {
      var box = el('div', {}, panel);
      el('h4', { text: title }, box);
      var shown = values.filter(function (v) { return v != null; });
      if (!shown.length) { el('div', { class: 'empty', text: '—' }, box); return; }
      var bins = 9, lo = Math.min.apply(null, shown), hi = Math.max.apply(null, shown);
      if (hi <= lo) hi = lo + 1;
      var counts = new Array(bins).fill(0);
      shown.forEach(function (v) { counts[Math.min(bins - 1, Math.floor((v - lo) / (hi - lo) * bins))]++; });
      var top = Math.max.apply(null, counts), W = 210, H = 64, chart = svg('svg', { viewBox: '0 0 ' + W + ' ' + (H + 12) }, box);
      counts.forEach(function (count, k) {
        var height = top ? count / top * (H - 8) : 0;
        svg('rect', { x: k * (W / bins) + 1, y: H - height, width: W / bins - 2, height: height, fill: '#6ea8dc', rx: 1.5 }, chart);
      });
      var first = svg('text', { x: 0, y: H + 11, fill: '#a6a6a6' }, chart); first.textContent = Math.round(lo) + unit;
      var last = svg('text', { x: W, y: H + 11, fill: '#a6a6a6', 'text-anchor': 'end' }, chart); last.textContent = Math.round(hi) + unit;
    }
    histogram('注视时长（毫秒）', d.fixations.filter(function (f) { return !f.blink_like; }).map(function (f) { return f.ms; }), ' ms');
    histogram('扫视幅度（像素）', d.saccades.map(function (s) { return s[2]; }), ' px');
    var grid9 = el('div', {}, panel);
    el('h4', { text: '注视时间在九宫格里的占比' }, grid9);
    var cells = el('div', { class: 'ninety' }, grid9);
    d.grid.forEach(function (share) { el('span', { text: share == null ? '—' : Math.round(share * 100) + '%' }, cells); });
  };

  Dashboard.prototype.drawQuality = function (wrap) {
    var q = this.data.quality, names = [['eye_fps', '眼相机帧率', q.eye_fps, ' 帧/秒'], ['pupil_rate', '瞳孔检出率', q.pupil_rate, ''],
      ['gaze_valid_rate', '注视有效率', q.gaze_valid_rate, ''], ['support_share', '标定范围内占比', q.support_share, ''],
      ['precision_px', '注视稳定度', q.precision_px, ' 像素'], ['no_eyes_s', '未见眼睛', q.no_eyes_s, ' 秒'], ['loss_s', '信号丢失', q.loss_s, ' 秒']];
    var figures = el('div', { class: 'figures' }, wrap);
    names.forEach(function (item) {
      var box = el('div', { class: 'figure' }, figures);
      var value = el('span', { class: 'value' }, box);
      value.textContent = item[2] == null ? '—' : (item[0] === 'eye_fps' || item[0] === 'precision_px' || item[0] === 'no_eyes_s' || item[0] === 'loss_s' ? px(item[2]) : pct(item[2]));
      if (item[3]) el('small', { text: item[3] }, value);
      var level = (q.levels || {})[item[0]];
      if (level) el('span', { class: 'grade is-' + level, text: gradeName(level) }, value);
      el('span', { class: 'label', text: item[1] }, box);
    });
    var support = q.levels && q.levels.support_share === 'bad';
    el('p', { class: 'sub', text: support ? '大部分注视点在标定范围以外：位置偏差可能明显变大。自然环境录像建议换覆盖更大画面的标定方式（如卡片标定）。' :
      '外推的注视点已计入各项指标，它们的误差比标定范围内的点大。' }, wrap);
  };

  Dashboard.prototype.drawObjects = function (wrap) {
    var self = this, objects = this.data.objects, panel = el('div', { class: 'panel' }, wrap);
    el('h3', { text: '目标兴趣' }, panel);
    el('p', { class: 'sub', text: '检出目标 ' + objects.objects_seen + ' 个，其中被注视过 ' + objects.objects_looked + ' 个；落在目标里的注视时间占全部注视时间的 ' + pct(objects.time_share) +
      (objects.coverage == null ? '' : '；有检测结果的时间占有效注视点的 ' + pct(objects.coverage)) + '。' }, panel);
    var elsewhere = Object.keys(objects.elsewhere || {}).filter(function (kind) { return objects.elsewhere[kind] > 0; });
    if (elsewhere.length) {
      var why = { no_detection: '没有检测结果', not_in_a_box: '注视点不在任何检出目标的框里', few_hits: '落在同一个框里的采样点太少' };
      el('p', { class: 'sub', text: '没有落到目标上的注视时间：' + elsewhere.map(function (kind) { return (why[kind] || kind) + ' ' + objects.elsewhere[kind] + ' 毫秒'; }).join('，') +
        '。一段注视要过半的采样点落在同一个框里才算看了它。' }, panel);
    }
    if (!objects.rows.length) { el('div', { class: 'empty', text: '任务段里没有注视落在检出目标上。' }, panel); }
    else {
      var scroll = el('div', { class: 'scrollbox' }, panel);
      var table = el('table', {}, scroll);
      var head = el('tr', {}, el('thead', {}, table));
      ['目标', '类别', '首次注视', '注视次数', '注视时长', '占比', '回看'].forEach(function (name, index) {
        el('th', { class: index >= 2 ? 'num' : '', text: name }, head);
      });
      var body = el('tbody', {}, table);
      objects.rows.forEach(function (row) {
        var line = el('tr', { 'data-object': row.id }, body);
        var first = el('td', {}, line);
        if (row.thumb) el('img', { class: 'thumb', src: row.thumb, alt: '' }, first);
        first.appendChild(document.createTextNode(' #' + row.id));
        el('td', { text: esc(row['class']) }, line);
        el('td', { class: 'num', text: row.first_fix_s + ' s' }, line);
        el('td', { class: 'num', text: row.fixations }, line);
        el('td', { class: 'num', text: row.fix_ms + ' ms' }, line);
        el('td', { class: 'num', text: pct(row.share) }, line);
        el('td', { class: 'num', text: row.revisits }, line);
      });
    }
    if (objects.transitions.length) {
      var chips = el('div', { class: 'chips' }, panel);
      objects.transitions.slice(0, 12).forEach(function (t) {
        el('span', { class: 'chip', text: '#' + t.from + ' → #' + t.to + ' × ' + t.count }, chips);
      });
    }
    var bands = el('div', { style: 'margin-top:10px' }, panel);
    el('h4', { class: 'sub', text: '每个目标什么时候被看（任务段 ' + this.data.meta.range_s[0] + '–' + this.data.meta.range_s[1] + ' 秒）' }, bands);
    var t0 = this.data.meta.range_s[0], t1 = this.data.meta.range_s[1];
    objects.rows.slice(0, 12).forEach(function (row) {
      var line = el('div', { style: 'display:flex;align-items:center;gap:8px;margin-top:4px' }, bands);
      el('span', { class: 'sub', text: '#' + row.id + ' ' + esc(row['class']), style: 'width:110px;overflow:hidden;text-overflow:ellipsis' }, line);
      var band = el('div', { class: 'band' }, line);
      self.data.fixations.forEach(function (f) {
        if (f.object_id !== row.id || f.blink_like) return;
        var a = Math.max(0, (f.start - t0) / Math.max(t1 - t0, 1e-6) * 100), b = Math.min(100, (f.end - t0) / Math.max(t1 - t0, 1e-6) * 100);
        if (b > a) el('i', { style: 'left:' + a + '%;width:' + (b - a) + '%' }, band);
      });
    });
  };

  Dashboard.prototype.drawTable = function (wrap) {
    var self = this, d = this.data, panel = el('div', { class: 'panel' }, wrap);
    el('h3', { text: '注视明细（点一行选中，点表头排序）' }, panel);
    var sortKey = 'id', ascending = true;
    var table = el('table', {}, panel);
    var head = el('thead', {}, table);
    var columns = [['id', '#'], ['start', '开始（秒）'], ['end', '结束（秒）'], ['ms', '时长（毫秒）'], ['x', 'x（像素）'], ['y', 'y（像素）'],
                   ['rms', '稳定度（像素）'], ['support', '范围内占比'], ['object_class', '目标']];
    var headRow = el('tr', {}, head);
    var cells = {};
    columns.forEach(function (column) {
      var th = el('th', { class: column[0] === 'object_class' ? '' : 'num', text: column[1] }, headRow);
      cells[column[0]] = th;
      th.addEventListener('click', function () {
        if (sortKey === column[0]) ascending = !ascending; else { sortKey = column[0]; ascending = true; }
        draw();
      });
    });
    var body = el('tbody', {}, table);
    function draw() {
      var rows = d.fixations.slice().sort(function (a, b) {
        var va = a[sortKey], vb = b[sortKey];
        va = va == null ? -Infinity : va; vb = vb == null ? -Infinity : vb;
        return (va < vb ? -1 : va > vb ? 1 : 0) * (ascending ? 1 : -1);
      });
      body.innerHTML = '';
      rows.forEach(function (f) {
        var line = el('tr', { 'data-id': f.id }, body);
        if (f.blink_like) line.style.opacity = .55;
        el('td', { class: 'num', text: f.id + (f.blink_like ? '（疑似眨眼）' : '') }, line);
        el('td', { class: 'num', text: f.start.toFixed(2) }, line);
        el('td', { class: 'num', text: f.end.toFixed(2) }, line);
        el('td', { class: 'num', text: f.ms }, line);
        el('td', { class: 'num', text: px(f.x, 0) }, line);
        el('td', { class: 'num', text: px(f.y, 0) }, line);
        el('td', { class: 'num', text: px(f.rms) }, line);
        el('td', { class: 'num', text: pct(f.support) }, line);
        el('td', { text: f.object_id != null ? '#' + f.object_id + ' ' + esc(f.object_class) : '' }, line);
        line.addEventListener('click', function () { self.select(f.id); });
      });
    }
    draw();
    this.tableBody = body;
    this.info = el('div', { class: 'selected-info' }, panel);
  };

  Dashboard.prototype.drawSensitivity = function (wrap) {
    var details = el('details', {}, wrap), d = this.data;
    el('summary', { text: '阈值的灵敏度：注视次数和平均时长随半径、最短时长怎么变' }, details);
    var table = el('table', {}, details);
    var head = el('tr', {}, el('thead', {}, table));
    ['离散度半径（像素）', '最短注视时长（毫秒）', '注视次数', '平均时长（毫秒）'].forEach(function (name) { el('th', { class: 'num', text: name }, head); });
    var body = el('tbody', {}, table);
    d.sensitivity.forEach(function (row) {
      var line = el('tr', { class: row.radius_px === d.meta.params.radius_px && row.min_fixation_ms === d.meta.params.min_fixation_ms ? 'is-selected' : '' }, body);
      el('td', { class: 'num', text: row.radius_px }, line);
      el('td', { class: 'num', text: row.min_fixation_ms }, line);
      el('td', { class: 'num', text: row.fixations }, line);
      el('td', { class: 'num', text: row.mean_ms == null ? '—' : row.mean_ms }, line);
    });
  };

  Dashboard.prototype.drawFoot = function (wrap) {
    el('p', { class: 'sub', text: '口径：注视 = 注视点在画面里 ' + this.data.meta.params.radius_px + ' 像素内持续至少 ' +
      this.data.meta.params.min_fixation_ms + ' 毫秒；扫视是相邻注视之间 ' + (this.data.meta.params.saccade_max_ms || 150) + ' 毫秒以内、且多数采样点有注视点的间隔，' +
      '更长的或多数采样点没有注视点的间隔算不可观测间隔，不计入扫视；眨眼按瞳孔消失 ' +
      this.data.meta.params.blink_min_ms + '–' + this.data.meta.params.blink_max_ms + ' 毫秒数，是疑似事件。位置是场景画面的像素，没有换算成角度。' }, wrap);
    if (this.data.excel && !this.options.api) el('p', { class: 'sub', text: 'Excel 工作簿：' + esc(this.data.excel) + '，和这个页面在同一个文件夹（逐帧眼动数据和各项指标，范围和这份大屏一致）。' }, wrap);
  };

  Dashboard.prototype.select = function (id) {
    this.selected = id;
    var fixation = this.data.fixations.filter(function (f) { return f.id === id; })[0];
    if (!fixation) return;
    for (var key in this.mapDots) this.mapDots[key].querySelector('circle').setAttribute('stroke-width', key == id ? 6 : 3);
    var body = this.tableBody;
    Array.prototype.forEach.call(body.querySelectorAll('tr'), function (line) {
      line.classList.toggle('is-selected', line.getAttribute('data-id') == id);
    });
    this.info.textContent = '注视 #' + fixation.id + '：' + fixation.start.toFixed(2) + '–' + fixation.end.toFixed(2) + ' 秒（' + fixation.ms +
      ' 毫秒），位置 (' + Math.round(fixation.x) + ', ' + Math.round(fixation.y) + ') 像素，稳定度 ' + px(fixation.rms) +
      ' 像素，范围内样本 ' + pct(fixation.support) + (fixation.object_id != null ? '，目标 #' + fixation.object_id + ' ' + fixation.object_class : '');
  };

  Dashboard.prototype.recalculate = function () {
    var self = this, start = document.getElementById('dashStart'), end = document.getElementById('dashEnd');
    var body = { start: start ? start.value : '', end: end ? end.value : '' };
    this.recalcButton.disabled = true;
    this.status.textContent = '正在重算指标…';
    fetch('/api/offline/recalc', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (answer) {
        if (!answer.ok) { self.status.textContent = answer.error || '重算没有开始。'; self.recalcButton.disabled = false; return; }
        var generated = self.data.generated, tries = 0;
        var timer = setInterval(function () {
          tries++;
          fetch('/api/offline/dashboard', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (data) {
            if (data && data.ok === false) return;                       // 还没有结果，继续等
            if (data.generated !== generated || tries > 60) {
              clearInterval(timer);
              self.recalcButton.disabled = false;
              if (data.generated !== generated) {
                self.data = data; self.root.innerHTML = ''; self.draw();
                self.status.textContent = '已按新的任务段重算。';
              } else self.status.textContent = '等了一分钟还没有算完，稍后再打开。';
            }
          }).catch(function () {});
        }, 1500);
      })
      .then(null, function () { self.status.textContent = '连不上本地服务。'; self.recalcButton.disabled = false; });
  };

  // 画不出来时说的话。读不到数据是“连不上服务”；数据读到了但页面画到一半出错是另一回事，不能说成连不上
  function failed(root, message) {
    root.innerHTML = '';
    var box = el('div', { class: 'dash empty' }, root);
    box.textContent = message;
  }

  window.Dashboard = {
    render: function (root, data, options) { root.innerHTML = ''; new Dashboard(root, data, options).draw(); },
    fetchAndRender: function (root, options) {
      fetch('/api/offline/dashboard', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (data) {
        if (!data || data.ok === false) { root.innerHTML = '<div class="dash empty">还没有分析结果：先在“离线处理”里分析一段录像。</div>'; return; }
        window.Dashboard.render(root, data, options);
      }, function () {                                          // 只管读数据失败：请求没发出去，或读回来的不是数据
        failed(root, '连不上本地服务。请双击项目目录里的启动文件，不要直接打开这个网页。');
      }).catch(function (error) {                               // 画到一半出错：说清楚是页面的问题
        failed(root, '数据大屏没有画完（' + (error && error.message ? error.message : error) + '）。可以点“打开数据大屏”用单独的页面看，并把这个提示告诉维护者。');
      });
    }
  };
  if (window.DASHBOARD_DATA) {
    var booted = false;
    function boot() {
      if (booted) return; booted = true;
      var root = document.getElementById('dashboard');
      if (root) window.Dashboard.render(root, window.DASHBOARD_DATA);
    }
    document.addEventListener('DOMContentLoaded', boot);
    if (document.readyState !== 'loading') boot();
  }
})();
