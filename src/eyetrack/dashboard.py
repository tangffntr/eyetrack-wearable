"""The dashboard's data, the three PNG figures, and the standalone dashboard page.

:func:`build` gathers what the page needs into one dictionary (it becomes ``dashboard.json`` and, embedded,
the standalone ``数据大屏.html``). :func:`write_figures` writes the three PNG files for slides and reports —
their text is English on purpose, because a computer without Chinese fonts must still render them — and
returns the scene frame and the heatmap as JPEG data URLs for the page. :func:`write_dashboard` writes both.
"""
from __future__ import annotations
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .cli import dump_json

WEB = Path(__file__).resolve().parent / 'web'
MAP_W, MAP_H = 960, 540          # the scene picture as the page gets it
TIMELINE_POINTS = 1200           # at most this many points in a curve of the dashboard


def data_url(image, quality=80):
    ok, buffer = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok: raise RuntimeError('Cannot encode a dashboard image')
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.tobytes()).decode('ascii')


def data_url_image(path, quality=80, size=96):
    """A small picture file (a target thumbnail) as a data URL, resized to ``size`` at the long edge."""
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None: return None
    scale = size / max(image.shape[0], image.shape[1])
    if scale < 1: image = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
    return data_url(image, quality)


def _scene_small(middle):
    return cv2.resize(middle, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)


def heat_field(fixations, sigma_px):
    """Fixation time spread over the picture with a Gaussian kernel; scaled to the small picture."""
    scale = MAP_W / 1920.
    sigma = max(2., sigma_px * scale)
    field = np.zeros((MAP_H, MAP_W), np.float32)
    for f in fixations:
        x, y = f['x'] * scale, f['y'] * (MAP_H / 1080.)
        weight = f['end'] - f['start']
        x0, x1 = max(0, int(x - 3 * sigma)), min(MAP_W, int(x + 3 * sigma) + 1)
        y0, y1 = max(0, int(y - 3 * sigma)), min(MAP_H, int(y + 3 * sigma) + 1)
        if x1 <= x0 or y1 <= y0: continue
        columns = np.arange(x0, x1, dtype=np.float32) - x
        rows = np.arange(y0, y1, dtype=np.float32) - y
        field[y0:y1, x0:x1] += weight * np.exp(-(rows ** 2)[:, None] / (2 * sigma * sigma)) * \
            np.exp(-(columns ** 2)[None, :] / (2 * sigma * sigma))
    top = field.max()
    return field / top if top > 0 else field


def write_figures(output, rows, times, fixations, saccades, gaps, stretches, middle, params):
    """落点分布.png、扫视路径.png、时间轴.png, plus the scene and heatmap data URLs for the page.
    On the timeline's saccade row the stretches between two fixations that are not saccades (blinks, the
    gaze point missing) are drawn in a pale orange underneath."""
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    scene = _scene_small(middle)
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    field = heat_field(fixations, params['heatmap_sigma_px'])
    # The heatmap as the page gets it: a jet colouring of the field, faded in over the scene picture.
    coloured = cv2.applyColorMap((np.clip(field, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip(field * 2.2, 0, .88)[..., None]
    composed = (alpha * coloured + (1 - alpha) * scene).astype(np.uint8)
    # ---- 落点分布.png
    figure, axis = plt.subplots(figsize=(9.6, 5.4), dpi=130)
    axis.imshow(gray, cmap='gray', extent=(0, 1920, 1080, 0))
    image = axis.imshow(field, cmap='turbo', extent=(0, 1920, 1080, 0), alpha=.75)
    figure.colorbar(image, ax=axis, label='fixation time (s)')
    axis.set_title('Gaze distribution over the scene (fixation time, Gaussian smoothed)')
    axis.set_xlabel('scene x (px)'); axis.set_ylabel('scene y (px)')
    figure.tight_layout(); figure.savefig(output / '落点分布.png'); plt.close(figure)
    # ---- 扫视路径.png
    figure, axis = plt.subplots(figsize=(9.6, 5.4), dpi=130)
    axis.imshow(gray, cmap='gray', extent=(0, 1920, 1080, 0))
    if fixations:
        xs = [f['x'] for f in fixations]; ys = [f['y'] for f in fixations]
        axis.plot(xs, ys, '-', color='#ffd166', linewidth=1.2, alpha=.9)
        axis.scatter(xs, ys, s=46, color='#ffd166', edgecolors='#1b1b1b', zorder=3)
        for f in fixations:
            axis.annotate(str(f['id']), (f['x'], f['y']), textcoords='offset points', xytext=(6, 6),
                          color='#ffffff', fontsize=8, zorder=4)
    axis.set_title('Scanpath: fixation centres in order')
    axis.set_xlabel('scene x (px)'); axis.set_ylabel('scene y (px)')
    figure.tight_layout(); figure.savefig(output / '扫视路径.png'); plt.close(figure)
    # ---- 时间轴.png：有效性、注视、扫视、眨眼和丢失、瞳孔大小
    figure, axes = plt.subplots(5, 1, figsize=(11, 6.4), dpi=130, sharex=True,
                                gridspec_kw={'height_ratios': [1, 1, 1, 1.4, 1.6]})
    def ribbon(axis, items, colour, label):
        for start, end in items:
            axis.axvspan(start, end, color=colour, linewidth=0)
        axis.set_ylim(0, 1); axis.set_yticks([]); axis.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9)
    valid = [(times[i - 1], t) for i, t in enumerate(times)
             if i and rows[i]['gaze_ok'] and rows[i - 1]['gaze_ok'] and t - times[i - 1] <= .1]
    ribbon(axes[0], valid, '#4c78a8', 'valid')
    ribbon(axes[1], [(f['start'], f['end']) for f in fixations], '#59a14f', 'fix')
    ribbon(axes[2], [(g['start'], g['end']) for g in gaps], '#f6d5b0', 'gap')      # not a saccade: the way is not in the data
    ribbon(axes[2], [(s['start'], s['end']) for s in saccades], '#f28e2b', 'sac')
    for kind, colour, label in (('blink', '#e15759', 'blink'), ('loss', '#9c9c9c', 'loss'), ('no_eyes', '#b04a4a', 'no eyes')):
        ribbon(axes[3], [(s['start'], s['end']) for s in stretches if s['kind'] == kind], colour, label)
    step = max(1, len(times) // TIMELINE_POINTS)
    pick = times[::step]
    axes[4].plot(pick, [rows[i]['pupil'] if rows[i]['pupil'] is not None else np.nan for i in range(0, len(rows), step)],
                 color='#4c78a8', linewidth=.9)
    axes[4].set_ylabel('pupil px', fontsize=9); axes[4].set_xlabel('time (s)')
    axes[4].set_xlim(times[0], times[-1])
    figure.align_ylabels(axes)
    figure.tight_layout(); figure.savefig(output / '时间轴.png'); plt.close(figure)
    return {'scene': data_url(scene), 'heatmap': data_url(composed)}


def build(summary, fixations, saccades, gaps, stretches, windows, rows, times, figures, objects, thumbs, name=''):
    """One dictionary with everything the dashboard draws. Small and self-contained: the page loads it once."""
    step = max(1, len(times) // TIMELINE_POINTS)
    pick = list(range(0, len(rows), step))
    data = {
        'version': 1, 'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'recording': name,
        'meta': {'range_s': summary['range_s'], 'duration_s': summary['duration_s'], 'calibration': summary['calibration'],
                 'params': summary['params'], 'param_zh': summary['param_zh'],
                 'has_objects': objects is not None},
        'headline': {'duration_s': summary['duration_s'], 'fixations': summary['fixations']['count'],
                     'mean_fixation_ms': summary['fixations']['mean_ms'], 'fix_time_share': summary['fixations']['time_share'],
                     'saccades': summary['saccades']['count'], 'mean_saccade_px': summary['saccades']['mean_amplitude_px'],
                     'blinks_per_minute': summary['blinks']['per_minute'],
                     'gaze_valid_rate': summary['quality']['gaze_valid_rate'], 'pupil_mean_px': summary['pupil']['mean_px']},
        'fixations': [{'id': f['id'], 'start': round(f['start'], 3), 'end': round(f['end'], 3),
                       'ms': round((f['end'] - f['start']) * 1000), 'x': round(f['x'], 1), 'y': round(f['y'], 1),
                       'rms': round(f['rms'], 1), 'support': f.get('support_share'), 'blink_like': f['blink_like'],
                       'object_id': f.get('object_id'), 'object_class': f.get('object_class')} for f in fixations],
        'saccades': [[round(s['start'], 3), round(s['end'], 3), round(s['amplitude'], 1),
                      round(s['peak']) if s['peak'] is not None else None] for s in saccades],
        'gaps': [[round(g['start'], 3), round(g['end'], 3)] for g in gaps],
        'stretches': [[round(s['start'], 3), round(s['end'], 3), s['kind']] for s in stretches],
        'timeline': {'pupil_t': [round(times[i], 2) for i in pick],
                     'pupil': [round(rows[i]['pupil'], 1) if rows[i]['pupil'] is not None else None for i in pick],
                     'speed_t': [round(times[i], 2) for i in pick],
                     'speed': [round(rows[i]['speed']) if rows[i].get('speed') is not None else None for i in pick],
                     'valid_t': [round(times[i], 2) for i in pick],
                     'valid': [1 if rows[i]['gaze_ok'] else 0 for i in pick]},
        'windows': windows, 'grid': summary['distribution']['grid'],
        'quality': summary['quality'],                    # the page's quality row; without it the page stops half-way
        'images': {'scene': figures['scene'], 'heatmap': figures['heatmap']},
        'objects': None, 'sensitivity': summary['sensitivity'],
        'excel': None,                                    # set to the workbook's name once 眼动数据.xlsx is written
    }
    if objects is not None:
        rows_out = []
        for row in objects['rows']:
            thumb = thumbs.get(str(row['id'])) or thumbs.get(row['id'])
            rows_out.append({**row, 'thumb': thumb})
        data['objects'] = {'rows': rows_out[:30], 'classes': objects['classes'], 'transitions': objects['transitions'],
                           'objects_seen': objects['objects_seen'], 'objects_looked': objects['objects_looked'],
                           'time_share': objects['time_share'], 'coverage': objects.get('coverage'),
                           'elsewhere': objects.get('elsewhere') or {}}
    return data


def write_dashboard(output, data):
    """dashboard.json for the page, and the standalone 数据大屏.html with everything inside."""
    dump_json(output / 'dashboard.json', data)
    js = (WEB / 'dashboard.js').read_text(encoding='utf8')
    css = (WEB / 'dashboard.css').read_text(encoding='utf8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    page = ('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
            '<title>数据大屏</title>\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<link rel="icon" href="data:,">\n<style>\n{css}\n</style>\n</head>\n<body>\n'
            '<div id="dashboard" class="dash"></div>\n'
            f'<script>window.DASHBOARD_DATA = {payload};</script>\n'
            f'<script>\n{js}\n</script>\n</body>\n</html>\n')
    (output / '数据大屏.html').write_text(page, encoding='utf8')
