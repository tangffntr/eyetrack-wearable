"""Build the portable marker calibration card: an A4 sheet with an A6 ArUco card to cut out,
a second page of recording instructions, and a phone-display image of the same marker."""
from pathlib import Path
import json

import cv2
import numpy as np
import pymupdf
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from eyetrack.marker import DEFAULT_MARKER_ID, DICTIONARY_NAME, code_modules, detect_marker, make_detector
from eyetrack.marker_calibration import PROTOCOL, protocol_timing

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'calibration/marker_card_20261205'
PDF = OUT / '便携标定卡_A4_含录制说明.pdf'
ACCENT = HexColor('#4f25cc'); TEXT = HexColor('#201f1d'); MUTED = HexColor('#68635d'); SURFACE = HexColor('#f3f2f1'); RULE = HexColor('#b9b3ab')
CARD = (105 * mm, 148 * mm)      # A6 portrait once cut out
MARKER = 72 * mm                  # side of the black border of the printed code
pdfmetrics.registerFont(TTFont('MicrosoftYaHei', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
W, H = A4


def text(c, s, x, y, size=10, color=TEXT):
    c.setFillColor(color); c.setFont('MicrosoftYaHei', size); c.drawString(x, y, s)


def centred(c, s, x, y, size=10, color=TEXT):
    c.setFillColor(color); c.setFont('MicrosoftYaHei', size); c.drawCentredString(x, y, s)


def paragraph(c, s, x, y, width, size=10, color=TEXT, leading=None):
    """Draw wrapped text under its own width measurement; returns the next baseline."""
    leading = leading or size * 1.75; line = ''
    for ch in s:
        if pdfmetrics.stringWidth(line + ch, 'MicrosoftYaHei', size) > width:
            text(c, line, x, y, size, color); y -= leading; line = ''
        line += ch
    if line:
        text(c, line, x, y, size, color); y -= leading
    return y


def draw_marker(c, x, y, side):
    """Vector modules of the code including its one-module black border; (x, y) is the lower-left corner."""
    modules = code_modules(DEFAULT_MARKER_ID); n = modules.shape[0]; total = n + 2; unit = side / total
    c.setFillColor(black); c.rect(x, y, side, side, fill=1, stroke=0); c.setFillColor(white)
    for row in range(n):
        for col in range(n):
            if not modules[n - 1 - row, col]: c.rect(x + (col + 1) * unit, y + (row + 1) * unit, unit, unit, fill=1, stroke=0)


def header(c, title, subtitle, side_label):
    c.setFillColor(SURFACE); c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(ACCENT); c.roundRect(9 * mm, H - 18 * mm, 12 * mm, 8 * mm, 2 * mm, fill=1, stroke=0)
    centred(c, side_label, 15 * mm, H - 15.2 * mm, 9, white)
    text(c, title, 25 * mm, H - 15.5 * mm, 17); text(c, subtitle, 25 * mm, H - 22 * mm, 8.5, MUTED)


def card_page(c):
    header(c, '便携标定卡（不需要屏幕）', '沿虚线裁下，得到 105 × 148 mm 的 A6 卡片 ｜ 打印缩放选“实际大小 / 100%”', '正面')
    cw, ch = CARD; cx = (W - cw) / 2; top = H - 32 * mm; cy = top - ch
    # Card outline with crop marks outside it.
    c.setStrokeColor(RULE); c.setLineWidth(.5); c.setDash(2, 1.5); c.rect(cx, cy, cw, ch, stroke=1, fill=0); c.setDash()
    c.setFillColor(white); c.rect(cx + .6 * mm, cy + .6 * mm, cw - 1.2 * mm, ch - 1.2 * mm, fill=1, stroke=0)
    for x in (cx, cx + cw):
        for y in (cy, cy + ch):
            c.setStrokeColor(MUTED); c.setLineWidth(.5)
            c.line(x - 3 * mm if x == cx else x, y, x if x == cx else x + 3 * mm, y)
            c.line(x, y - 3 * mm if y == cy else y, x, y if y == cy else y + 3 * mm)
    mx = cx + (cw - MARKER) / 2; my = top - 16 * mm - MARKER
    # Nothing else is drawn near the code: it needs clean white space around its black border.
    draw_marker(c, mx, my, MARKER)
    ty = my - 14 * mm
    centred(c, '标定时只看：码正中央那个黑色小方块的中心', W / 2, ty, 10.5)
    centred(c, f'{DICTIONARY_NAME} ｜ 编号 {DEFAULT_MARKER_ID} ｜ 黑框边长 {MARKER / mm:.0f} mm', W / 2, ty - 6 * mm, 7.5, MUTED)
    centred(c, '放在眼前约 50–60 厘米 ｜ 卡面朝向眼镜，不要倾斜、不要反光', W / 2, ty - 13 * mm, 8.5, TEXT)
    centred(c, f'移动稍快，停下后稳住约 {PROTOCOL["hold_s"]:g} 秒；两段之间把卡片完全移出画面约 {PROTOCOL["card_away_s"]:g} 秒', W / 2, ty - 19 * mm, 8.5, TEXT)
    y = cy - 12 * mm
    y = paragraph(c, '打印：A4 单页或双面，缩放选“实际大小 / 100%”，不要选“适合纸张”。用哑光白纸或卡纸，黑色要够黑；不要塑封，亮膜反光会让相机认不出码。', 20 * mm, y, W - 40 * mm, 9.5)
    y = paragraph(c, '卡片尺寸不参与计算，打印略有缩放也可以用；关键是码在场景画面里要清楚、不太小（约 50 像素以上）。', 20 * mm, y + 1 * mm, W - 40 * mm, 9.5)
    y = paragraph(c, '没有打印机时，可以用手机全屏显示同目录的 marker_for_phone.png，亮度和对比度调到黑白分明。如果处理结果里检出帧很少，多半是距离太远、卡面太斜或屏幕反光、闪烁，改用打印卡片。', 20 * mm, y + 1 * mm, W - 40 * mm, 9.5)
    return (mx, my, MARKER)


def diagram(c, x, y, w, h):
    """Where to hold the card: numbered dots are the fitted positions in order, rings the checks."""
    c.setStrokeColor(MUTED); c.setLineWidth(.6); c.rect(x, y, w, h, stroke=1, fill=0)
    # Clockwise from top-left, the order the steps name.
    fitted = [(.5, .5), (.12, .12), (.5, .12), (.88, .12), (.88, .5), (.88, .88), (.5, .88), (.12, .88), (.12, .5)]
    check = [(.31, .31), (.69, .31), (.69, .69), (.31, .69)]
    c.setStrokeColor(HexColor('#c5c0e8')); c.setLineWidth(.7); c.setDash(1.2, 1.4)
    path = c.beginPath(); path.moveTo(x + .5 * w, y + .5 * h)
    for u, v in fitted[1:]: path.lineTo(x + u * w, y + (1 - v) * h)
    c.drawPath(path, stroke=1, fill=0); c.setDash()
    for n, (u, v) in enumerate(fitted, 1):
        c.setFillColor(ACCENT); c.circle(x + u * w, y + (1 - v) * h, 2.7 * mm, fill=1, stroke=0)
        centred(c, str(n), x + u * w, y + (1 - v) * h - 2.2, 6.5, white)
    for (u, v) in check:
        c.setStrokeColor(HexColor('#c7602a')); c.setLineWidth(1.1); c.circle(x + u * w, y + (1 - v) * h, 2.3 * mm, fill=0, stroke=1)
    text(c, '● 数字点：第一阶段（拟合），顺序 1–9', x, y - 5 * mm, 8, ACCENT)
    text(c, '○ 空心圈：第二阶段（检验）', x, y - 9.5 * mm, 8, HexColor('#c7602a'))


def timeline(c, x, y, w):
    """The sequence drawn to scale: one block per position, the task starts at the right-hand end."""
    timing = protocol_timing(); scale = w / timing['before_task_s']; h = 7 * mm; cursor = x
    bands = (('fit', PROTOCOL['fit_positions']), ('away', 1), ('check', PROTOCOL['validation_positions']), ('away', 1))
    for kind, count in bands:
        if kind == 'away':
            width = PROTOCOL['card_away_s'] * scale
            c.setStrokeColor(MUTED); c.setLineWidth(.5); c.setDash(1.5, 1.5); c.rect(cursor, y, width, h, stroke=1, fill=0); c.setDash()
            centred(c, '移出', cursor + width / 2, y + 2 * mm, 7, MUTED); cursor += width; continue
        for i in range(count):
            width = PROTOCOL['hold_s'] * scale
            c.setFillColor(ACCENT if kind == 'fit' else HexColor('#c7602a')); c.roundRect(cursor, y, width, h, 1 * mm, fill=1, stroke=0)
            centred(c, str(i + 1), cursor + width / 2, y + 2 * mm, 7, white); cursor += width
            if i < count - 1:
                width = PROTOCOL['move_s'] * scale
                c.setFillColor(HexColor('#dcd8f2')); c.rect(cursor, y + 1.5 * mm, width, h - 3 * mm, fill=1, stroke=0); cursor += width
    first_end = PROTOCOL['fit_positions'] * PROTOCOL['hold_s'] + (PROTOCOL['fit_positions'] - 1) * PROTOCOL['move_s']
    text(c, '0 秒', x, y - 4.5 * mm, 7.5, MUTED)
    centred(c, f"第一阶段：{PROTOCOL['fit_positions']} 处，每处约 {PROTOCOL['hold_s']:g} 秒，共 {first_end:g} 秒", x + first_end * scale / 2, y - 4.5 * mm, 7.8, ACCENT)
    second_end = timing['before_task_s'] - PROTOCOL['card_away_s']
    centred(c, f"第二阶段：检验 {PROTOCOL['validation_positions']} 处，约 {timing['phase_2_s']:g} 秒", x + (first_end + PROTOCOL['card_away_s'] + second_end) / 2 * scale, y - 4.5 * mm, 7.8, HexColor('#c7602a'))
    text(c, f"{first_end:g} 秒", x + first_end * scale + 1.5 * mm, y - 9 * mm, 7.5, MUTED)
    c.setFillColor(MUTED); c.setFont('MicrosoftYaHei', 7.5); c.drawRightString(x + w, y - 9 * mm, f"共 {timing['before_task_s']:g} 秒，然后开始任务")


def instructions_page(c):
    timing = protocol_timing()
    header(c, '录制说明：30 秒内完成标定', f'同一次佩戴内连续完成 ｜ 标定部分共约 {timing["before_task_s"]:g} 秒 ｜ 需要：眼镜、手机双路录制、这张卡片', '说明')
    hold = f"{PROTOCOL['hold_s']:g} 秒"; away = f"{PROTOCOL['card_away_s']:g} 秒"
    steps = [
        ('1  戴好并调整', '戴好眼镜，调好眼相机让眼图里瞳孔清楚。之后到录制结束都不要再碰眼镜。'),
        ('2  举卡', '卡片举在佩戴者眼前约 50–60 厘米（一臂距离），卡面朝向眼镜。自己举或请人举都可以，全程距离大致不变。'),
        (f'3  开始录制 → 第一阶段（拟合，约 {timing["phase_1_s"]:g} 秒）', f'录制开始约 1 秒后再开始：先在正前方中心停稳，再按“上左、上中、上右、右中、右下、下中、左下、左中”走一圈（下图中数字 1–9）。每处停稳约 {hold}，位置之间移动稍快。越靠边越好，移到佩戴者说“快看不见了”的位置最合适。'),
        ('4  怎么看', '佩戴者只用眼睛跟着看码正中央黑色小方块的中心。头保持朝前，尽量少动，不必僵硬，可以自然眨眼。'),
        ('5  分段', f'第一阶段结束后，把卡片完全移出画面约 {away}。程序靠“卡片消失”区分阶段，不要省略。'),
        (f'6  第二阶段（检验，约 {timing["phase_2_s"]:g} 秒）', f'走内圈 4 个点（下图中空心圈），每处同样停稳约 {hold}。这 4 个点不参与拟合，只用来检验标定准不准。'),
        ('7  正式任务', f'再次把卡片移出画面约 {away}，然后做要记录的真实任务。'),
        ('8  停止录制', '保存原始双路录像、逐帧 CSV 和 diagnostics，再交回处理。'),
    ]
    y = H - 32 * mm
    for title, body in steps:
        text(c, title, 18 * mm, y, 10.5, ACCENT); y -= 5.8 * mm
        y = paragraph(c, body, 18 * mm, y, W - 36 * mm, 9.5) - 3 * mm
    # The sequence to scale, then the position map on the right and advice for poor results on the left.
    y -= 4 * mm; text(c, '节奏（按秒画到比例）', 18 * mm, y, 10.5, ACCENT)
    timeline(c, 18 * mm, y - 12 * mm, W - 36 * mm)
    y -= 33 * mm
    diagram(c, W - 18 * mm - 54 * mm, y - 36 * mm, 54 * mm, 36 * mm)
    text(c, '卡片位置示意', 18 * mm, y - 3 * mm, 10.5, ACCENT)
    y = paragraph(c, '先中心，再沿外圈按数字走一圈；检验走内圈 4 个空心圈。', 18 * mm, y - 9.5 * mm, W - 36 * mm - 60 * mm, 9.3) + 1.5 * mm
    text(c, '如果结果不理想', 18 * mm, y - 3 * mm, 10.5, ACCENT)
    fy = y - 9.5 * mm
    for line in ('检出帧很少：卡片太远（码在画面里小于约 50 像素）、卡面太斜，或反光。',
                 '停留段不够：每处至少稳住约 0.8 秒，建议 1 秒多；位置之间移动要果断，不要缓慢漂移。',
                 '阶段分错：两段之间卡片一定要完全消失 1 秒以上（建议 1.5 秒）；也可以在处理时手动指定分界时间。',
                 f'赶时间：可省掉第二阶段（少约 {timing["phase_2_s"] + timing["card_away_s"]:g} 秒），但没有独立的检验结果。',
                 '想看得更准：第一阶段尽量靠边，标定覆盖的画面越大，后面外推越少。'):
        fy = paragraph(c, '· ' + line, 18 * mm, fy, W - 36 * mm - 60 * mm, 9.3) + 1.2 * mm


def phone_image():
    """White square with the marker for full-screen display; the code keeps its quiet margin."""
    modules = code_modules(DEFAULT_MARKER_ID); n = modules.shape[0]; unit = 120
    side = (n + 2) * unit; margin = 3 * unit; total = side + 2 * margin
    image = np.full((total, total), 255, np.uint8); o = margin
    image[o:o + side, o:o + side] = 0
    # Image rows run downward, so the first code row is drawn at the top.
    for row in range(n):
        for col in range(n):
            if not modules[row, col]: image[o + (row + 1) * unit:o + (row + 2) * unit, o + (col + 1) * unit:o + (col + 2) * unit] = 255
    found = detect_marker(image, make_detector())
    assert found['detected'] and np.allclose(found['center'], [(total - 1) / 2] * 2, atol=1.5), found
    cv2.imwrite(str(OUT / 'marker_for_phone.png'), image)
    return {'pixels': [total, total], 'marker_side_px': side, 'detected_centre_px': found['center']}


def verify_pdf(marker_box):
    """Rasterise page 1 and check that the printed code decodes where it was drawn."""
    doc = pymupdf.open(str(PDF)); dpi = 200; page = doc[0]
    pix = page.get_pixmap(dpi=dpi); image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    image = np.ascontiguousarray(image[..., ::-1]); scale = dpi / 72
    found = detect_marker(image, make_detector())
    x, y, side = marker_box
    expected = [(x + side / 2) * scale, (H - y - side / 2) * scale]
    assert found['detected'], 'printed code does not decode'
    error = float(np.linalg.norm(np.array(found['center']) - expected))
    assert error < 2.5 and abs(found['side_px'] - side * scale) < 3, (found, expected)
    assert abs(found['side_ratio'] - 1) < .02, found
    for n in (0, 1):
        doc[n].get_pixmap(dpi=110).save(str(OUT / f'page_{n + 1}.png'))
    text_overflow = [n + 1 for n in (0, 1) if any(b[3] > page.rect.height for b in doc[n].get_text('blocks'))]
    assert not text_overflow, text_overflow
    return {'centre_error_px_at_200dpi': error, 'marker_side_px_at_200dpi': found['side_px'], 'pages': len(doc)}


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF), pagesize=A4, pageCompression=1)
    c.setTitle('穿戴式眼动 便携标定卡'); c.setAuthor('穿戴式眼动项目')
    box = card_page(c); c.showPage(); instructions_page(c); c.showPage(); c.save()
    phone = phone_image(); check = verify_pdf(box)
    manifest = {'paper': 'A4 portrait; page 1 holds an A6 card (105 x 148 mm) to cut out, page 2 the instructions',
                'card_size_mm': [105, 148], 'marker': {'dictionary': DICTIONARY_NAME, 'id': DEFAULT_MARKER_ID, 'black_border_side_mm': MARKER / mm,
                                                        'fixation_target': 'centre of the black module in the middle of the code'},
                'print_scale_matters': False, 'phone_image': phone, 'pdf_check': check,
                'protocol': {**PROTOCOL, 'distance_cm': list(PROTOCOL['distance_cm']), 'timing_s': protocol_timing(), 'time_budget_s': 30,
                             'order': 'centre, then the outer ring clockwise from top-left (fitted); inner ring of four (validation only)',
                             'head': 'facing forward, small movements allowed'},
                'processing': 'python -m eyetrack.marker_calibration detect / fit, then eyetrack.apply_calibration for the task segment',
                'scope': '2D eye-to-scene mapping at the distance the card was held; not 3D gaze, and gaze beyond the covered area is extrapolation'}
    (OUT / 'card_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'pdf': str(PDF), 'phone': phone, 'check': check}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
