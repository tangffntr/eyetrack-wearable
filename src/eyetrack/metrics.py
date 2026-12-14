"""Eye-movement metrics for one recording, from results that were computed earlier.

    python -m eyetrack.metrics --recording R --eye-results E --mapping M --output METRICS
        [--start S] [--end T] [--objects DIR]

Nothing is fitted here. The mapping is applied to every eye sample the way the videos do it, then the
gaze samples of the task segment are grouped into fixations (dispersion threshold, I-DT), the stretches
between them become saccades, and the stretches without a pupil become suspected blinks, signal loss or
"no eyes in view". Everything is written into ``output``: tables (CSV with BOM, English headers),
``summary.json``, a Chinese report, three PNG figures, the data of the dashboard
(``dashboard.json``, written by :mod:`eyetrack.dashboard`, which also writes the standalone page), and the
Excel workbook ``眼动数据.xlsx`` for later research (:mod:`eyetrack.workbook`: every frame of the range in one
row, and every metric table).

Positions are scene pixels, durations milliseconds, speeds pixels per second, pupil size the longer axis
of the fitted ellipse in pixels. Nothing is converted to degrees or millimetres: the scene camera's field
of view has never been measured, and the pupil's physical size is not validated.

When ``--objects`` points at a folder with ``detections.jsonl`` (written by :mod:`eyetrack.objects`),
every gaze sample is matched against the nearest detection in time and every fixation gets the object it
looked at; the per-object, per-class and transition tables are written into the objects folder then.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from .apply_calibration import DRAWN, load_eye_samples, map_sample, support_hull
from .cli import dump_json
from .recording import read_index

# 事件识别和统计的默认参数；页面的“重新计算”可以改最常用的几个（实施方案 5.2、十四）
PARAMS = {'radius_px': 50., 'min_fixation_ms': 100., 'gap_ms': 75., 'min_saccade_px': 20.,
          'peak_speed_min_px': 50., 'blink_min_ms': 40., 'blink_max_ms': 400., 'loss_max_ms': 2000.,
          'no_eyes_ms': 2000., 'window_s': 10., 'heatmap_sigma_px': 40.,
          'blink_fix_max_ms': 500., 'blink_fix_pupil': .7, 'blink_fix_jump_px': 100.}
PARAM_ZH = {'radius_px': '注视离散度半径', 'min_fixation_ms': '最短注视时长', 'gap_ms': '注视内容许中断',
            'min_saccade_px': '最小扫视幅度', 'peak_speed_min_px': '峰值速度的最小扫视幅度',
            'blink_min_ms': '最短眨眼', 'blink_max_ms': '最长眨眼', 'loss_max_ms': '信号丢失上限',
            'no_eyes_ms': '未见眼睛下限', 'window_s': '时间窗', 'heatmap_sigma_px': '热力图高斯核',
            'blink_fix_max_ms': '疑似眨眼注视的时长上限', 'blink_fix_pupil': '疑似眨眼的瞳孔比例',
            'blink_fix_jump_px': '疑似眨眼的跳动距离'}
# 数据质量的分档（实施方案 5.5）：好、一般、差；fps 是眼相机的实际帧率
LEVELS = (('gaze_valid_rate', .90, .70), ('pupil_rate', .90, .70), ('support_share', .80, .50), ('eye_fps', 100., 60.))
LEVEL_ZH = {'gaze_valid_rate': '注视有效率', 'pupil_rate': '瞳孔检出率', 'support_share': '标定范围内占比', 'eye_fps': '眼相机帧率'}
MAPPING_ZH = {'mapped_in_support': '标定范围内', 'extrapolated': '外推', 'out_of_scene': '出画'}
THUMB = 96            # 目标缩略图的边长（像素）
MATCH_US = 50_000     # 注视样本和目标检测配对的最大时间差
BLINK_WINDOW_MS = 50.  # 眨眼前、后这么久之内都要有检出的瞳孔


def level(key, value):
    """'' for a value that cannot be judged, else 'ok'、'mid' or 'bad'."""
    if value is None: return ''
    for name, good, mid in LEVELS:
        if name == key: return 'ok' if value >= good else ('mid' if value >= mid else 'bad')
    return ''


def _median(values):
    return float(np.median(values)) if len(values) else None


def pupil_size(row):
    """The longer axis of the pupil ellipse (pixels) when a pupil was detected, else None. A failed detection
    leaves zeros, or an ellipse too odd to use, in the row; those must not count as a very small pupil."""
    if row['status_2d'] != 'valid': return None
    axes = [float(row[k]) for k in ('ellipse_axis0_px', 'ellipse_axis1_px') if row.get(k) not in (None, '')]
    return max(axes) if axes else None


def gaze_rows(eye, model, hull):
    """The mapping applied to every eye row, without interpolating: a row keeps its own status.
    The eye row itself comes along as ``raw`` (what the Excel workbook writes column by column)."""
    rows = []
    for row in eye:
        point, status, distance = map_sample(model, row, hull)
        rows.append({'eye_frame': int(row['frame']), 'host_us': int(row['host_batch_us']),
                     'pupil_ok': row['status_2d'] == 'valid',
                     'gaze_ok': status in DRAWN,
                     'status_2d': row['status_2d'], 'mapping_status': status, 'x': float(point[0]) if point is not None else None,
                     'y': float(point[1]) if point is not None else None, 'pupil': pupil_size(row), 'raw': row})
    return rows


def group_fixations(samples, params):
    """Fixations of a run of usable samples ``[(t_s, x, y, pupil), ...]`` in order.

    A fixation is a stretch in which every sample stays within ``radius_px`` of the stretch's centre;
    a stretch survives when it lasts at least ``min_fixation_ms``. A gap without usable samples of up to
    ``gap_ms`` inside a fixation does not end it. Returns the kept fixations and the samples each one holds.
    """
    radius, shortest, gap = params['radius_px'], params['min_fixation_ms'] / 1000., params['gap_ms'] / 1000.
    fixations, current = [], []
    def centre(points):
        points = np.asarray(points, float)
        return points.mean(0)
    def close(points):
        if points and points[-1][0] - points[0][0] >= shortest - 1e-9: fixations.append(points)
    for sample in samples:
        if current and sample[0] - current[-1][0] > gap: close(current); current = []
        if current:
            xs = np.asarray([p[1:3] for p in current] + [sample[1:3]], float)
            if np.sqrt(((xs - xs.mean(0)) ** 2).sum(1).max()) > radius:
                close(current); current = []
        current.append(sample)
    close(current)
    return fixations


def merge_small_jumps(fixations, min_saccade_px, samples):
    """Fixations whose centres are less than ``min_saccade_px`` apart are one fixation, when the movement
    between them was actually sampled (the stretches between are then eye movement below the smallest
    saccade worth counting). Two runs of the same position separated by a blink stay two: merging them
    would count the blink as gaze. Centres, spreads and pupils are recomputed."""
    times = [s[0] for s in samples]
    def centre(points): return np.asarray([p[1:3] for p in points], float).mean(0)
    def sampled_between(a, b):
        lo = bisect_right(times, a[-1][0]); hi = bisect_left(times, b[0][0])   # samples strictly between the two fixations
        return hi > lo
    merged = True
    while merged and len(fixations) > 1:
        merged = False
        for k in range(len(fixations) - 1):
            if float(np.linalg.norm(centre(fixations[k + 1]) - centre(fixations[k]))) < min_saccade_px \
                    and sampled_between(fixations[k], fixations[k + 1]):
                fixations[k] = fixations[k] + fixations[k + 1]; del fixations[k + 1]; merged = True; break
    return fixations


def fixation_record(number, points):
    """One fixation's numbers: centre, spread (root mean square distance to the centre), pupil, time."""
    array = np.asarray([p[1:3] for p in points], float)
    centre = array.mean(0); deltas = np.sqrt(((array - centre) ** 2).sum(1))
    pupils = [p[3] for p in points if p[3] is not None]
    times = [p[0] for p in points]
    return {'id': number, 'start': times[0], 'end': times[-1], 'x': float(centre[0]), 'y': float(centre[1]),
            'rms': float(np.sqrt((deltas ** 2).mean())), 'n': len(points),
            'pupil': _median(np.asarray(pupils, float)) if pupils else None}


def detect_saccades(fixations, samples, params):
    """One saccade between each pair of neighbouring fixations: the stretch between the last sample of one
    and the first sample of the next. Peak speed is only given for saccades of at least
    ``peak_speed_min_px``: below that the sample noise dominates. Speeds come from pairs of usable
    samples at most 40 ms apart inside the stretch."""
    times = [s[0] for s in samples]
    out = []
    for k in range(len(fixations) - 1):
        a, b = fixations[k], fixations[k + 1]
        lo = bisect_right(times, a['end']); hi = bisect_right(times, b['start'])
        amplitude = math.hypot(b['x'] - a['x'], b['y'] - a['y'])
        peak = None
        if amplitude >= params['peak_speed_min_px']:
            for j in range(lo, hi):
                if j == 0: continue
                dt = samples[j][0] - samples[j - 1][0]
                if 0 < dt <= .040:
                    speed = math.hypot(samples[j][1] - samples[j - 1][1], samples[j][2] - samples[j - 1][2]) / dt
                    peak = speed if peak is None else max(peak, speed)
        out.append({'id': k + 1, 'start': a['end'], 'end': b['start'], 'amplitude': amplitude,
                    'peak': peak, 'from': a['id'], 'to': b['id']})
    return out


def mark_blink_fixations(fixations, params, median_pupil):
    """A very short fixation whose pupil is much smaller than usual and that jumps away and straight back
    is probably the detector fitting a pupil at the edge of a closing eye: it is marked and kept out of
    the fixation statistics (实施方案 5.2). Needs the neighbouring fixations to judge, so it runs once the
    list is complete."""
    limit, share, jump = params['blink_fix_max_ms'] / 1000., params['blink_fix_pupil'], params['blink_fix_jump_px']
    for k, fixation in enumerate(fixations):
        before = fixations[k - 1] if k else None; after = fixations[k + 1] if k + 1 < len(fixations) else None
        away = before is not None and math.hypot(fixation['x'] - before['x'], fixation['y'] - before['y']) > jump
        back = after is not None and before is not None and math.hypot(after['x'] - before['x'], after['y'] - before['y']) <= jump
        small = fixation['pupil'] is not None and median_pupil and fixation['pupil'] < share * median_pupil
        fixation['blink_like'] = bool(fixation['end'] - fixation['start'] < limit and away and back and small)
    return fixations


def _add_stretch(out, start_t, end_t):
    """Sort one pupil-less stretch by its duration (实施方案 5.2 的分桶); shorter than the smallest blink it is noise."""
    duration = (end_t - start_t) * 1000
    if duration < PARAMS['blink_min_ms']: kind = 'noise'
    elif duration <= PARAMS['blink_max_ms']: kind = 'blink'
    elif duration <= PARAMS['loss_max_ms']: kind = 'loss'
    else: kind = 'no_eyes'
    if kind != 'noise': out.append({'kind': kind, 'start': start_t, 'end': end_t, 'ms': duration})


def stretches_without_pupil(rows, times, params):
    """Bounded runs of rows without a detected pupil, sorted into suspected blinks, signal loss and
    “no eyes in view” (实施方案 5.2). The stretch runs from the first row without a pupil to the last
    one; at this frame rate the rows on both sides are within the 50 ms a blink asks for."""
    out, run = [], None
    for i, row in enumerate(rows):
        if not row['pupil_ok']:
            run = [i, i] if run is None else [run[0], i]
        elif run is not None:
            _add_stretch(out, times[run[0]], times[run[1]]); run = None
    if run is not None: _add_stretch(out, times[run[0]], times[run[1]])
    return out


def sensitivity(samples, params):
    """Fixation count and mean duration for a grid around the default radius and shortest duration, so the
    choice of threshold can be judged from the data itself (实施方案 5.2)."""
    table = []
    for radius in (params['radius_px'] / 2, params['radius_px'], params['radius_px'] * 2):
        for shortest in (.060, params['min_fixation_ms'] / 1000., .150):
            found = group_fixations(samples, {**params, 'radius_px': radius, 'min_fixation_ms': shortest * 1000.})
            durations = [f[-1][0] - f[0][0] for f in found]
            table.append({'radius_px': radius, 'min_fixation_ms': shortest * 1000.,
                          'fixations': len(found), 'mean_ms': round(float(np.mean(durations)) * 1000) if durations else None})
    return table


def windows_table(times, rows, fixations, saccades, blinks, params):
    """Per-time-window numbers (实施方案 5.3): the last row may be shorter than the window."""
    width = params['window_s']; out = []
    if not times: return out
    start = times[0]; total = times[-1]
    while start < total - 1e-9:
        stop = min(start + width, total)
        def inside(stretch): return stretch['end'] > start and stretch['start'] < stop
        span_fix = [f for f in fixations if inside(f)]
        span_sac = [s for s in saccades if inside(s)]
        span_blink = [b for b in blinks if inside(b)]
        select = [r for r, t in zip(rows, times) if start <= t < stop]
        usable = [r for r in select if r['gaze_ok']]
        pupils = [r['pupil'] for r in select if r['pupil'] is not None]
        durations = [(min(f['end'], stop) - max(f['start'], start)) * 1000 for f in span_fix]
        out.append({'start': round(start, 2), 'end': round(stop, 2), 'fixations': len(span_fix),
                    'mean_fixation_ms': round(float(np.mean(durations))) if durations else None,
                    'saccades': len(span_sac), 'blinks': sum(b['kind'] == 'blink' for b in span_blink),
                    'pupil_mean_px': round(float(np.mean(pupils)), 1) if pupils else None,
                    'gaze_valid_share': round(len(usable) / len(select), 3) if select else None})
        start = stop
    return out


def nine_grid(fixations, size):
    """Share of fixation time over a 3×3 grid of the scene picture."""
    width, height = size; grid = [0.] * 9
    for f in fixations:
        column = min(2, max(0, int(f['x'] / (width / 3)))); row = min(2, max(0, int(f['y'] / (height / 3))))
        grid[row * 3 + column] += f['end'] - f['start']
    total = sum(grid)
    return [round(g / total, 4) for g in grid] if total else [None] * 9


def nearest_detection(detections, det_times, t):
    """The detection sample nearest in time to ``t`` (at most ``MATCH_US`` away), or None."""
    j = bisect_right(det_times, t) - 1                    # the last sample at or before t ...
    if j + 1 < len(det_times) and (j < 0 or abs(det_times[j + 1] - t) < abs(det_times[j] - t)): j = j + 1   # ... or the first after it
    if j < 0 or abs(det_times[j] - t) > MATCH_US / 1e6: return None
    return detections[j]


def sample_objects(rows, times, detections):
    """For every gaze sample the object it lies in: the smallest box that holds the gaze point, for the
    detection sample nearest in time (at most ``MATCH_US`` away). ``(object id, class)`` or None, one
    per row. This is what the Excel workbook notes beside every frame and what fixations are judged by."""
    if not detections: return [None] * len(rows)
    det_times = [d['t'] for d in detections]
    out = []
    for row, t in zip(rows, times):
        hit, area = None, None
        if row['gaze_ok']:
            found = nearest_detection(detections, det_times, t)
            if found:
                for box in found['boxes']:
                    x0, y0, x1, y1 = box['xyxy']
                    if x0 <= row['x'] <= x1 and y0 <= row['y'] <= y1:
                        this = (x1 - x0) * (y1 - y0)
                        if area is None or this < area: hit, area = (box['id'], box['class']), this
        out.append(hit)
    return out


def associate_objects(fixations, times, hits):
    """The object each fixation looked at: the object under the gaze point (see :func:`sample_objects`)
    for at least half of the fixation's samples that lie on one."""
    for fixation in fixations:
        lo = bisect_right(times, fixation['start'] - MATCH_US / 1e6); hi = bisect_right(times, fixation['end'] + MATCH_US / 1e6)
        votes = Counter(hit for hit in hits[lo:hi] if hit)
        counted = sum(votes.values())
        if counted and votes.most_common(1)[0][1] >= .5 * counted:
            fixation['object_id'], fixation['object_class'] = votes.most_common(1)[0][0]


def sample_events(fixations, saccades, stretches, times):
    """Which fixation, saccade and pupil-less stretch every sample belongs to: three lists, one entry per
    sample. A fixation takes the samples from its first to its last, the first one included (it used to be
    left out, so the first sample of a fixation had no event); the saccade from one fixation to the next
    also takes the next fixation's first sample (the one it lands on); a stretch of rows without a pupil
    takes all the rows in it. A sample can be in a fixation and in a stretch at the same time (a blink
    inside a fixation that was bridged), so all three are given."""
    fixation_id, saccade_id, loss_id = [None] * len(times), [None] * len(times), [None] * len(times)
    for f in fixations:
        for i in range(bisect_left(times, f['start']), bisect_right(times, f['end'])): fixation_id[i] = f['id']
    for s in saccades:
        for i in range(bisect_right(times, s['start']), bisect_right(times, s['end'])): saccade_id[i] = s['id']
    for number, s in enumerate(stretches, 1):
        for i in range(bisect_left(times, s['start']), bisect_right(times, s['end'])): loss_id[i] = number
    return fixation_id, saccade_id, loss_id


def object_tables(fixations, detections, size):
    """Per-object and per-class eye metrics, and how looking moved from one object to the next
    (实施方案 7.4). ``detections`` gives when each object was in view."""
    seen, looked = {}, {}
    for d in detections:
        for box in d['boxes']:
            span = seen.setdefault(box['id'], [d['t'], d['t'], box['class']])
            span[1] = max(span[1], d['t'])
    order = [f for f in fixations if not f.get('blink_like')]
    for f in order:
        if f.get('object_id') is None: continue
        row = looked.setdefault(f['object_id'], {'id': f['object_id'], 'class': f['object_class'], 'first_fix': f['start'],
                                                 'count': 0, 'ms': 0., 'revisits': -1, 'last_end': None})
        row['count'] += 1; row['ms'] += (f['end'] - f['start']) * 1000
        row['first_fix'] = min(row['first_fix'], f['start'])
        row['revisits'] += row['last_end'] is not None
        row['last_end'] = f['end']
    total_ms = sum(f['end'] - f['start'] for f in order) * 1000
    rows_out = []
    for object_id, row in looked.items():
        visible = seen.get(object_id)
        rows_out.append({'id': object_id, 'class': row['class'],
                         'visible_ms': round((visible[1] - visible[0]) * 1000) if visible else None,
                         'first_seen_s': round(visible[0], 2) if visible else None,
                         'first_fix_s': round(row['first_fix'], 2), 'fixations': row['count'],
                         'fix_ms': round(row['ms']), 'share': round(row['ms'] / total_ms, 4) if total_ms else None,
                         'revisits': max(0, row['revisits'])})
    rows_out.sort(key=lambda r: -r['fix_ms'])
    classes = {}
    for row in rows_out:
        aggregated = classes.setdefault(row['class'], {'class': row['class'], 'objects': 0, 'fixations': 0, 'fix_ms': 0})
        aggregated['objects'] += 1; aggregated['fixations'] += row['fixations']; aggregated['fix_ms'] += row['fix_ms']
    transitions = Counter()
    previous = None
    for f in order:
        current = f.get('object_id')
        if current is not None and previous is not None and current != previous: transitions[(previous, current)] += 1
        if current is not None: previous = current
    return rows_out, list(classes.values()), [{'from': a, 'to': b, 'count': n} for (a, b), n in transitions.most_common()]


# ---------------------------------------------------------------- the command

def core(rows, times, size, params, calibration, detections=None):
    """Everything that does not touch the files: events, metrics, tables. ``times`` are seconds from the
    first scene frame. Returns ``(summary, fixations, saccades, stretches, windows, objects)``."""
    usable = [(t, r['x'], r['y'], r['pupil']) for r, t in zip(rows, times) if r['gaze_ok']]
    found = group_fixations(usable, params)
    found = merge_small_jumps(found, params['min_saccade_px'], usable)
    pupils = np.asarray([r['pupil'] for r in rows if r['pupil'] is not None], float)
    median_pupil = float(np.median(pupils)) if len(pupils) else None
    fixations = [fixation_record(k + 1, points) for k, points in enumerate(found)]
    mark_blink_fixations(fixations, params, median_pupil)
    kept = [f for f in fixations if not f['blink_like']]
    # 每个注视里“标定范围内”样本的占比：外推点多的注视，位置更没有把握
    inside = [r['mapping_status'] == 'mapped_in_support' for r in rows]
    starts = times
    for fixation in fixations:
        lo = bisect_right(starts, fixation['start']); hi = bisect_right(starts, fixation['end'])
        span = [inside[i] for i in range(lo, hi)]
        fixation['support_share'] = round(sum(span) / len(span), 3) if span else None
    saccades = detect_saccades(kept, usable, params)
    stretches = stretches_without_pupil(rows, times, params)
    hits = sample_objects(rows, times, detections) if detections else None
    if hits: associate_objects(kept, times, hits)
    duration = times[-1] - times[0]
    frames = len(rows)
    counted = Counter(r['mapping_status'] for r in rows)
    pupil_ok = sum(r['pupil_ok'] for r in rows)
    gaze_ok = sum(r['gaze_ok'] for r in rows)
    support = sum(r['mapping_status'] == 'mapped_in_support' for r in rows)
    # 每个可用样本的即时速度：和上一个可用样本（间隔不超过 40 毫秒）的距离除以时间
    for r in rows: r['speed'] = None
    last = None
    for i, (r, t) in enumerate(zip(rows, times)):
        if r['gaze_ok']:
            if last is not None and 0 < t - last[0] <= .040:
                r['speed'] = math.hypot(r['x'] - last[1], r['y'] - last[2]) / (t - last[0])
            last = (t, r['x'], r['y'])
    fix_ms = sum(f['end'] - f['start'] for f in kept) * 1000
    path_length = sum(s['amplitude'] for s in saccades)
    first, last = (kept[0], kept[-1]) if kept else (None, None)
    speed_pairs = [s['peak'] for s in saccades if s['peak'] is not None]
    amplitudes = [s['amplitude'] for s in saccades]
    durations = [(f['end'] - f['start']) * 1000 for f in kept]
    blinks = [s for s in stretches if s['kind'] == 'blink']
    summary = {
        'range_s': [round(times[0], 2), round(times[-1], 2)], 'duration_s': round(duration, 2),
        'params': dict(params), 'param_zh': dict(PARAM_ZH),
        'quality': {
            'eye_frames': frames, 'eye_fps': round((frames - 1) / duration, 1) if duration > 0 else None,
            'pupil_rate': round(pupil_ok / frames, 4) if frames else None,
            'gaze_valid_rate': round(gaze_ok / frames, 4) if frames else None,
            'support_share': round(support / gaze_ok, 4) if gaze_ok else None,
            'no_eyes_s': round(sum(s['ms'] for s in stretches if s['kind'] == 'no_eyes') / 1000, 2),
            'loss_s': round(sum(s['ms'] for s in stretches if s['kind'] == 'loss') / 1000, 2),
            'precision_px': round(_median([f['rms'] for f in kept]), 1) if kept else None,
            'levels': {key: level(key, None) for key, _, _ in ()}},
        'fixations': {'count': len(kept), 'per_minute': round(len(kept) / (duration / 60), 1) if duration else None,
                      'mean_ms': round(float(np.mean(durations))) if durations else None,
                      'median_ms': round(float(np.median(durations))) if durations else None,
                      'std_ms': round(float(np.std(durations)), 1) if durations else None,
                      'max_ms': round(max(durations)) if durations else None,
                      'total_s': round(fix_ms / 1000, 2), 'time_share': round(fix_ms / (duration * 1000), 4) if duration else None,
                      'blink_like': sum(f['blink_like'] for f in fixations)},
        'saccades': {'count': len(saccades), 'per_minute': round(len(saccades) / (duration / 60), 1) if duration else None,
                     'mean_amplitude_px': round(float(np.mean(amplitudes)), 1) if amplitudes else None,
                     'median_amplitude_px': round(float(np.median(amplitudes)), 1) if amplitudes else None,
                     'mean_ms': round(float(np.mean([s['end'] - s['start'] for s in saccades])) * 1000) if saccades else None,
                     'peak_median': round(float(np.median(speed_pairs))) if speed_pairs else None,
                     'peak_max': round(max(speed_pairs)) if speed_pairs else None,
                     'path_px': round(path_length), 'efficiency':
                     (round(math.hypot(last['x'] - first['x'], last['y'] - first['y']) / path_length, 3)
                      if path_length and first is not None else None)},
        'blinks': {'count': len(blinks), 'per_minute': round(len(blinks) / (duration / 60), 1) if duration else None,
                   'mean_ms': round(float(np.mean([b['ms'] for b in blinks]))) if blinks else None,
                   'median_ms': round(float(np.median([b['ms'] for b in blinks]))) if blinks else None},
        'pupil': {'mean_px': round(float(np.mean(pupils)), 1) if len(pupils) else None,
                  'median_px': round(float(np.median(pupils)), 1) if len(pupils) else None,
                  'std_px': round(float(np.std(pupils)), 1) if len(pupils) else None, 'note': '椭圆长轴，像素；不是毫米'},
        'distribution': {'grid': nine_grid(kept, size), 'status_counts': dict(counted)},
        'sensitivity': sensitivity(usable, params),
        'calibration': calibration,
    }
    summary['quality']['levels'] = {key: level(key, summary['quality'][key]) for key, _, _ in LEVELS}
    windows = windows_table(times, rows, kept, saccades, stretches, params)
    objects = None
    if detections:
        table, classes, transitions = object_tables(kept, detections, size)
        objects = {'rows': table, 'classes': classes, 'transitions': transitions,
                   'objects_seen': len({b['id'] for d in detections for b in d['boxes']}),
                   'objects_looked': len(table),
                   'time_share': round(sum(r['fix_ms'] or 0 for r in table) / (fix_ms or 1), 4) if table else 0.}
    return summary, fixations, saccades, stretches, windows, objects


def write_tables(output, summary, fixations, saccades, stretches, windows, rows, times, objects):
    """The CSV files and the Chinese report. CSV headers are English, the files carry a BOM so that Excel
    opens them directly; the names and definitions live in the report and in ``summary.json``."""
    def csv_write(name, header, rows_out):
        output.mkdir(parents=True, exist_ok=True)
        with (output / name).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f); writer.writerow(header); writer.writerows(rows_out)
    csv_write('fixations.csv', ('id', 'start_s', 'end_s', 'duration_ms', 'x_px', 'y_px', 'rms_px', 'n_samples', 'support_share', 'suspected_blink', 'object_id', 'object_class'),
              [(f['id'], round(f['start'], 3), round(f['end'], 3), round((f['end'] - f['start']) * 1000), round(f['x'], 1), round(f['y'], 1),
                round(f['rms'], 1), f['n'], f.get('support_share') if f.get('support_share') is not None else '', int(f['blink_like']),
                f.get('object_id', ''), f.get('object_class', '')) for f in fixations])
    csv_write('saccades.csv', ('id', 'start_s', 'end_s', 'duration_ms', 'amplitude_px', 'peak_speed_px_s', 'from_fixation', 'to_fixation'),
              [(s['id'], round(s['start'], 3), round(s['end'], 3), round((s['end'] - s['start']) * 1000), round(s['amplitude'], 1),
                round(s['peak']) if s['peak'] is not None else '', s['from'], s['to']) for s in saccades])
    csv_write('blinks.csv', ('kind', 'start_s', 'end_s', 'duration_ms'),
              [(s['kind'], round(s['start'], 3), round(s['end'], 3), round(s['ms'])) for s in stretches])
    csv_write('windows.csv', ('start_s', 'end_s', 'fixation_count', 'mean_fixation_ms', 'saccade_count', 'blink_count', 'pupil_mean_px', 'gaze_valid_share'),
              [(w['start'], w['end'], w['fixations'], w['mean_fixation_ms'] or '', w['saccades'], w['blinks'], w['pupil_mean_px'] or '', w['gaze_valid_share'] if w['gaze_valid_share'] is not None else '') for w in windows])
    fixation_id, saccade_id, _ = sample_events(fixations, saccades, stretches, times)
    def event(i):                                       # the saccade names the sample it lands on, as before
        return f'saccade {saccade_id[i]}' if saccade_id[i] else (f'fixation {fixation_id[i]}' if fixation_id[i] else '')
    csv_write('gaze_events.csv', ('eye_frame', 't_s', 'host_batch_us', 'status_2d', 'mapping_status', 'x_scene_px', 'y_scene_px',
                                  'speed_px_s', 'pupil_axis_px', 'event', 'object_id', 'object_class'),
              [(r.get('eye_frame', i + 1), round(t, 4), r.get('host_us', ''), r['status_2d'], r['mapping_status'],
                round(r['x'], 1) if r['gaze_ok'] else '', round(r['y'], 1) if r['gaze_ok'] else '',
                round(r['speed']) if r.get('speed') is not None else '',
                round(r['pupil'], 1) if r['pupil'] is not None else '', event(i),
                r.get('object_id', ''), r.get('object_class', '')) for i, (r, t) in enumerate(zip(rows, times))])
    flat = []
    def walk(prefix, value):
        if isinstance(value, dict):
            for key, item in value.items(): walk(f'{prefix}.{key}' if prefix else key, item)
        elif isinstance(value, list): walk(prefix, {str(i): item for i, item in enumerate(value)})
        else: flat.append((prefix, value))
    walk('', summary)
    csv_write('metrics_overview.csv', ('metric', 'value', 'note'), flat)
    dump_json(output / 'summary.json', summary)
    return report(summary, windows, objects if isinstance(objects, dict) else None)


def report(summary, windows, objects):
    """《眼动指标报告.md》：口径、参数、结果和注意事项，全是这次分析自己的数字。"""
    q, f, s, b, p = summary['quality'], summary['fixations'], summary['saccades'], summary['blinks'], summary['pupil']
    calibration = summary['calibration']
    def num(value, unit='', digits=1):
        return '—' if value is None else (f'{value:g}{unit}')
    lines = ['# 眼动指标报告', '',
             f"- 录像段：从 {summary['range_s'][0]} 秒到 {summary['range_s'][1]} 秒，共 {summary['duration_s']} 秒。",
             f"- 眼动检测和标定来自已有的分析结果；位置单位是场景画面的像素（{calibration.get('output_scale', '1920×1080')}），时长单位是毫秒。没有换算成角度或毫米。",
             f"- 标定：{calibration.get('method_zh', '—')}，{num(calibration.get('fit_points'), ' 个拟合点')}；"
             f"误差中位数：拟合点 {num(calibration.get('in_sample'))} 像素，留一交叉验证 {num(calibration.get('cross_validated'))} 像素，独立检验 {num(calibration.get('held_out'))} 像素。",
             '', '## 事件识别的参数', '']
    lines += [f'- {PARAM_ZH[key]}：{value}' for key, value in summary['params'].items()]
    lines += ['', '## 数据质量', '', '| 指标 | 数值 | 分档 |', '|---|---|---|']
    names = {'eye_frames': '眼帧数', 'eye_fps': '眼相机帧率（帧/秒）', 'pupil_rate': '瞳孔检出率', 'gaze_valid_rate': '注视有效率',
             'support_share': '标定范围内占比', 'no_eyes_s': '未见眼睛（秒）', 'loss_s': '信号丢失（秒）', 'precision_px': '注视稳定度（像素，越小越稳）'}
    for key, name in names.items():
        value = q[key]
        shown = f'{value:.0%}' if key in ('pupil_rate', 'gaze_valid_rate', 'support_share') else num(value)
        grade = q['levels'].get(key, '')
        grade = {'ok': '好', 'mid': '一般', 'bad': '差'}.get(grade, '—')
        lines.append(f'| {name} | {shown} | {grade} |')
    lines += ['', '## 注视', '', f"- {f['count']} 次（每分钟 {num(f['per_minute'])} 次）；平均 {num(f['mean_ms'])} 毫秒，中位 {num(f['median_ms'])} 毫秒，"
              f"标准差 {num(f['std_ms'])} 毫秒，最长 {num(f['max_ms'], digits=0)} 毫秒。",
              f"- 注视总时长 {num(f['total_s'], ' 秒', 2)}，占这段的 {f['time_share']:.0%}。" if f['time_share'] is not None else '- 没有识别出注视。',
              f"- 另有 {f['blink_like']} 个极短的“注视”被标为疑似眨眼，没有计入。" if f['blink_like'] else '',
              '', '## 扫视', '', f"- {s['count']} 次（每分钟 {num(s['per_minute'])} 次）；幅度平均 {num(s['mean_amplitude_px'])} 像素、中位 {num(s['median_amplitude_px'])} 像素；平均时长 {num(s['mean_ms'], digits=0)} 毫秒。",
              f"- 峰值速度（幅度 ≥ {summary['params']['peak_speed_min_px']:g} 像素的扫视）：中位 {num(s['peak_median'], digits=0)} 像素/秒，最大 {num(s['peak_max'], digits=0)} 像素/秒。",
              f"- 扫视路径总长 {num(s['path_px'], digits=0)} 像素；路径效率 {s['efficiency'] if s['efficiency'] is not None else '—'}（首尾直线距离除以路径总长，1 为一直走过去）。",
              '', '## 眨眼（疑似）', '', f"- {b['count']} 次（每分钟 {num(b['per_minute'])} 次）；时长平均 {num(b['mean_ms'], digits=0)} 毫秒，中位 {num(b['median_ms'], digits=0)} 毫秒。",
              '- 眨眼按“瞳孔短暂消失”数出，没有和眼睑图像核对过；低头、遮挡也会造成短暂消失。星瞳对同样的指标也只作采集质量使用。']
    lines += ['', '## 瞳孔', '', f"- 大小（椭圆长轴）：平均 {num(p['mean_px'])} 像素，中位 {num(p['median_px'])} 像素，标准差 {num(p['std_px'])} 像素。",
              '- 二维椭圆的像素长度，受拍摄角度、眼睑遮挡和光线影响；自然环境里光线变化大，解释要谨慎。']
    if b['per_minute'] is not None and b['per_minute'] > 40:
        lines += ['- **眨眼率明显偏高**（安静时一般每分钟 10–20 次）：低头、遮挡或检测丢失也会造成瞳孔短暂消失，被计进了眨眼。'
                  '看时间轴图里这些片段对应的环境，解释时把这一段的数据当作参考。']
    if objects:
        lines += ['', '## 目标兴趣', '', f"- 检出目标 {objects['objects_seen']} 个，其中被注视过 {objects['objects_looked']} 个；"
                  f"落在目标里的注视时间占全部注视时间的 {objects['time_share']:.0%}。", '',
                  '| 目标 | 类别 | 首次注视（秒） | 注视次数 | 注视时长（毫秒） | 占比 | 回看次数 |', '|---|---|---|---|---|---|---|']
        for row in objects['rows'][:20]:
            lines.append(f"| #{row['id']} | {row['class']} | {row['first_fix_s']} | {row['fixations']} | {row['fix_ms']} | "
                         f"{row['share']:.0%} | {row['revisits']} |")
    lines += ['', '## 随时间（每 %g 秒）' % summary['params']['window_s'], '',
              '| 起 | 止 | 注视次数 | 平均注视（毫秒） | 扫视 | 眨眼 | 瞳孔（像素） | 注视有效率 |', '|---|---|---|---|---|---|---|---|']
    for w in windows:
        lines.append(f"| {w['start']} | {w['end']} | {w['fixations']} | {w['mean_fixation_ms'] or '—'} | {w['saccades']} | "
                     f"{w['blinks']} | {w['pupil_mean_px'] or '—'} | {w['gaze_valid_share'] if w['gaze_valid_share'] is not None else '—'} |")
    lines += ['', '## 阈值的灵敏度', '', '注视的次数和平均时长随离散度半径、最短时长怎么变（本段数据）：', '',
              '| 半径（像素） | 最短时长（毫秒） | 注视次数 | 平均时长（毫秒） |', '|---|---|---|---|']
    for row in summary['sensitivity']:
        lines.append(f"| {row['radius_px']:g} | {row['min_fixation_ms']:g} | {row['fixations']} | {row['mean_ms'] or '—'} |")
    lines += ['', '## 注意', '',
              '- “注视”指注视点在画面里基本不动；戴着眼镜转头盯着同一个东西时也算。边走边看前方时眼睛相对头不动，也会算作注视。',
              '- 位置是二维映射算出的场景画面像素；标定只对标定距离有效，看其他距离的东西有系统偏差（视差）；标定范围外的点是外推，离得越远越不可靠。',
              '- 数字只描述这一段录像；要比较不同录像，请用同样的标定方式、同样的任务段取法和同样的参数。']
    return '\n'.join(lines) + '\n'


def run(recording, eye_run, mapping_path, output, *, start_s=None, end_s=None, params=None, objects=None):
    """The whole step: read the earlier results, compute, write. ``output`` is the ``metrics`` folder."""
    from . import dashboard, workbook          # the workbook reads this module's helpers: imported here, not above
    output.mkdir(parents=True, exist_ok=True)
    model = json.loads(Path(mapping_path).read_text(encoding='utf8'))
    correspondences = json.loads((Path(mapping_path).parent / 'correspondences.json').read_text(encoding='utf8'))
    hull = support_hull(model, correspondences)
    eye, eyes = load_eye_samples(Path(recording), Path(eye_run))
    scenes = read_index(Path(recording) / 'environment-frames.csv')
    origin = scenes[0].host_batch_us
    params = {**PARAMS, **(params or {})}
    rows = gaze_rows(eye, model, hull)
    origin_us = scenes[0].host_batch_us
    times = [(r['host_us'] - origin_us) / 1e6 for r in rows]
    lo = 0. if start_s is None else start_s
    hi = times[-1] if end_s is None else end_s
    keep = [i for i, t in enumerate(times) if lo - 1e-9 <= t <= hi + 1e-9]
    if len(keep) < 2: raise ValueError(f'这一段太短，里面不到两个眼帧（{lo:.1f}–{hi:.1f} 秒）。')
    rows = [rows[i] for i in keep]; times = [times[i] for i in keep]
    detections = None
    if objects:
        path = Path(objects) / 'detections.jsonl'
        if path.is_file():
            detections = [json.loads(line) for line in path.open(encoding='utf8')]
            detections = [d for d in detections if lo - MATCH_US / 1e6 <= d['t'] <= hi + MATCH_US / 1e6]
    scene_times = [(s.host_batch_us - origin_us) / 1e6 for s in scenes]
    mid = scenes[min(len(scenes) - 1, max(0, int(np.searchsorted(scene_times, (times[0] + times[-1]) / 2))))]
    import cv2
    with (Path(recording) / 'environment.mjpeg').open('rb') as stream:
        from .recording import read_jpeg
        data = read_jpeg(stream, mid)
        middle = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if middle is None: raise ValueError('取任务段中间的场景帧失败。')
    size = (float(model['output_scale'][0]), float(model['output_scale'][1]))
    if (middle.shape[1], middle.shape[0]) != tuple(int(v) for v in size): raise ValueError('场景画面的分辨率和标定时不一样。')
    report_json = Path(mapping_path).parent / ('accuracy_zh.json' if (Path(mapping_path).parent / 'accuracy_zh.json').is_file() else 'accuracy_summary.json')
    calibration = calibration_figures(report_json) if report_json.is_file() else {}
    calibration['method_zh'] = calibration.get('method_zh', '已有标定')
    calibration['output_scale'] = list(size)
    began = time.perf_counter()
    summary, fixations, saccades, stretches, windows, object_tables_made = core(rows, times, size, params, calibration, detections)
    objects_dir = Path(objects) if objects else None
    written_objects = None
    if object_tables_made is not None and objects_dir is not None:
        written_objects = write_object_files(objects_dir, object_tables_made, fixations, detections, recording)
    summary['objects'] = {'seen': object_tables_made['objects_seen'], 'looked': object_tables_made['objects_looked'],
                          'time_share': object_tables_made['time_share']} if object_tables_made else None
    kept_fix = [f for f in fixations if not f['blink_like']]
    text = write_tables(output, summary, fixations, saccades, stretches, windows, rows, times, object_tables_made)
    (output / '眼动指标报告.md').write_text(text, encoding='utf8')
    figures = dashboard.write_figures(output, rows, times, kept_fix, saccades, stretches, middle, params)
    thumbs = {str(object_id): dashboard.data_url_image(objects_dir / name) for object_id, name in
              sorted((written_objects or {}).get('thumbs', {}).items())} if objects_dir is not None else {}
    dashboard_data = dashboard.build(summary, fixations, saccades, stretches, windows, rows, times, figures,
                                     object_tables_made, thumbs, name=Path(recording).name)
    # The Excel workbook (every frame and every metric table). When it fails, the rest stands: the page
    # then has no export button and the log says why.
    try:
        scene_numbers = [s.frame for s in scenes]
        latest = np.searchsorted(scene_times, times, side='right') - 1        # the scene frame shown when each eye frame came
        scene_of = [scene_numbers[k] if k >= 0 else None for k in latest]
        workbook.write(output / workbook.NAME, name=Path(recording).name, summary=summary, fixations=fixations, saccades=saccades,
                       stretches=stretches, windows=windows, rows=rows, times=times, scene_of=scene_of,
                       hits=sample_objects(rows, times, detections) if detections else None, objects=object_tables_made)
        dashboard_data['excel'] = workbook.NAME
    except Exception as error:
        print(f'Excel 工作簿没有写成（其余结果不受影响）：{type(error).__name__}: {error}', flush=True)
    dashboard.write_dashboard(output, dashboard_data)
    summary['compute_seconds'] = round(time.perf_counter() - began, 2)
    print(json.dumps({'output': str(output), 'fixations': summary['fixations']['count'], 'saccades': summary['saccades']['count'],
                      'blinks': summary['blinks']['count'], 'gaze_valid_rate': summary['quality']['gaze_valid_rate']}, ensure_ascii=False))
    return summary


def calibration_figures(path):
    """The three error medians and the calibration's name, from the report that fitting wrote."""
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if 'in_sample' in data and 'median_px' in (data.get('in_sample') or {}):        # slides, accuracy_zh.json
        held = data.get('held_out') or {}
        return {'method_zh': '幻灯片标定', 'fit_points': data.get('fit_points'), 'model_kind': data.get('model_kind'),
                'in_sample': data['in_sample'].get('median_px'), 'cross_validated': data['cross_validated'].get('median_px'),
                'held_out': held.get('median_px')}
    if 'in_sample' in data:                                                          # card, accuracy_summary.json
        held = data.get('held_out') or {}
        far = held.get('far_from_fit_dwells', 0)
        median = (held.get('their_center_error_px') or held.get('center_error_px') or {}).get('median_px') if far or held.get('dwells') else None
        return {'method_zh': '卡片标定', 'fit_points': data.get('fit_points') or (data.get('in_sample') or {}).get('dwells'),
                'model_kind': data.get('model_kind'), 'in_sample': (data.get('in_sample') or {}).get('center_error_px', {}).get('median_px'),
                'cross_validated': (data.get('cross_validated') or {}).get('center_error_px', {}).get('median_px'), 'held_out': median}
    return {}


def write_object_files(objects_dir, tables, fixations, detections, recording):
    """object_summary.csv、class_summary.csv、transitions.csv 和每个目标的一张缩略图，写进 objects 文件夹。"""
    import cv2
    from .recording import read_jpeg, write_image
    objects_dir.mkdir(parents=True, exist_ok=True)
    rows, classes, transitions = tables['rows'], tables['classes'], tables['transitions']
    with (objects_dir / 'object_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['id', 'class'])
        writer.writeheader(); writer.writerows(rows)
    with (objects_dir / 'class_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'objects', 'fixations', 'fix_ms'])
        writer.writeheader(); writer.writerows(classes)
    with (objects_dir / 'transitions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f); writer.writerow(['from_object', 'to_object', 'count'])
        writer.writerows([(t['from'], t['to'], t['count']) for t in transitions])
    # 每个目标一张缩略图：它置信度最高的那一次检测，从场景画面上裁下来
    best = {}
    for d in detections:
        for box in d['boxes']:
            score = box['conf'] * (box['xyxy'][2] - box['xyxy'][0]) * (box['xyxy'][3] - box['xyxy'][1])
            if box['id'] not in best or score > best[box['id']][0]: best[box['id']] = (score, d, box)
    thumbs = {}
    if best:
        with (Path(recording) / 'environment.mjpeg').open('rb') as stream:
            from .recording import read_index
            scenes = read_index(Path(recording) / 'environment-frames.csv')
            by_frame = {s.frame: s for s in scenes}
            done = set()
            for object_id, (_, d, box) in sorted(best.items()):
                record = by_frame.get(d.get('frame'))
                if record is None: continue
                data = read_jpeg(stream, record)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None: continue
                x0, y0, x1, y1 = [int(v) for v in box['xyxy']]
                margin = int(.12 * max(x1 - x0, y1 - y0))
                crop = image[max(0, y0 - margin):min(image.shape[0], y1 + margin), max(0, x0 - margin):min(image.shape[1], x1 + margin)]
                if crop.size == 0: continue
                scale = THUMB / max(crop.shape[0], crop.shape[1])
                crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))))
                name = f'thumb_{object_id}.jpg'
                write_image(objects_dir / name, crop, 85)
                thumbs[object_id] = name
    return {'thumbs': thumbs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', required=True)
    parser.add_argument('--eye-results', required=True)
    parser.add_argument('--mapping', required=True, help='mapping.json；旁边要有 correspondences.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--start', type=float, help='秒，从第一个场景帧算起；默认录像开头')
    parser.add_argument('--end', type=float, help='秒；默认录像结尾')
    parser.add_argument('--objects', help='目标检测的文件夹（detections.jsonl）；有就把注视和目标配对')
    parser.add_argument('--radius', type=float, dest='radius_px')
    parser.add_argument('--min-fixation', type=float, dest='min_fixation_ms')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    params = {k: v for k, v in (('radius_px', args.radius_px), ('min_fixation_ms', args.min_fixation_ms)) if v is not None}
    run(root / args.recording, root / args.eye_results, root / args.mapping, root / args.output,
        start_s=args.start, end_s=args.end, params=params, objects=args.objects)


if __name__ == '__main__':
    main()
