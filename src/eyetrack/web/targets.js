/* 屏幕标定的目标：外观与 calibration/ 里生成的幻灯片一致（13.333 x 7.5 英寸的画布，
   灰底、四角标记、同心圆环），这样场景画面里的目标可以沿用现有的检测方法。 */
(function (global) {
  'use strict';
  var IN_PER_WIDTH = 13.333333;
  var CORNERS = [[0.03, 0.055], [0.97, 0.055], [0.97, 0.945], [0.03, 0.945]];   // 四角标记的位置，幻灯片全画布归一化坐标
  var SIZE = { cornerWhite: 0.17, cornerBlack: 0.085, ring: 0.18, ringWhite: 0.105, ringDot: 0.037 };   // 英寸
  var BACKGROUND = '#808080', INK = '#101010', WHITE = '#FFFFFF';

  function slideRect(width, height) {   // 16:9 的幻灯片放进 width x height，居中
    var w = width, h = width * 9 / 16;
    if (h > height) { h = height; w = height * 16 / 9; }
    return { x: (width - w) / 2, y: (height - h) / 2, w: w, h: h };
  }

  function fitCanvas(canvas) {   // 画布的像素数跟随它在屏幕上的大小
    var dpr = global.devicePixelRatio || 1;
    var w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  }

  function disc(ctx, x, y, diameter, colour) {
    ctx.fillStyle = colour; ctx.beginPath(); ctx.arc(x, y, diameter / 2, 0, Math.PI * 2); ctx.fill();
  }

  function square(ctx, x, y, side, colour) {
    ctx.fillStyle = colour; ctx.fillRect(x - side / 2, y - side / 2, side, side);
  }

  /* 画一页标定幻灯片。target 为 {x_norm, y_norm} 时在相应位置画一个圆环目标，否则只有灰底和四角标记。
     caption 是最下面正中的一行深色小字（检查屏幕时显示识别情况）：在目标搜索区域之外，也不压着四角标记。 */
  function drawSlide(canvas, target, caption) {
    fitCanvas(canvas);
    var ctx = canvas.getContext('2d'), r = slideRect(canvas.width, canvas.height), u = r.w / IN_PER_WIDTH, i, x, y;
    ctx.fillStyle = '#000000'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = BACKGROUND; ctx.fillRect(r.x, r.y, r.w, r.h);
    for (i = 0; i < CORNERS.length; i++) {
      x = r.x + CORNERS[i][0] * r.w; y = r.y + CORNERS[i][1] * r.h;
      square(ctx, x, y, SIZE.cornerWhite * u, WHITE); square(ctx, x, y, SIZE.cornerBlack * u, INK);
    }
    if (target) {
      x = r.x + target.x_norm * r.w; y = r.y + target.y_norm * r.h;
      disc(ctx, x, y, SIZE.ring * u, INK); disc(ctx, x, y, SIZE.ringWhite * u, WHITE); disc(ctx, x, y, SIZE.ringDot * u, INK);
    }
    if (caption) {
      ctx.fillStyle = INK; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.font = Math.max(14, r.w * 0.011) + 'px "Bahnschrift", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif';
      ctx.fillText(caption, r.x + r.w / 2, r.y + r.h * 0.968);
    }
  }

  /* 把日程展开成时间轴（秒）：每个目标显示 duration_s，然后是 gap_s 的空白灰底。 */
  function timeline(slides) {
    var steps = [], t = 0, i, s;
    for (i = 0; i < slides.length; i++) {
      s = slides[i];
      steps.push({ index: i, t0: t, t1: t + s.duration_s, target: s });
      t += s.duration_s;
      if (s.gap_s > 0) { steps.push({ index: -1 - i, t0: t, t1: t + s.gap_s, target: null }); t += s.gap_s; }
    }
    return { steps: steps, total: t };
  }

  global.CalibrationSlides = { drawSlide: drawSlide, timeline: timeline, slideRect: slideRect };
})(window);
