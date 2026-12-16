"""Eye-movement metrics for one recording, from results that were computed earlier.

    python -m eyetrack.metrics --recording R --eye-results E --mapping M --output METRICS
        [--start S] [--end T] [--objects DIR]

Nothing is fitted here. The mapping is applied to every eye sample the way the videos do it, then the
gaze samples of the task segment are grouped into fixations (dispersion threshold, I-DT). Between two
neighbouring fixations there is either a saccade (short, with gaze points along the way) or an
unobservable gap (a blink, looking down, the mapping out of the picture: not a saccade), and the
stretches without a pupil become suspected blinks, signal loss or "no eyes in view". Everything is written
into ``output``: tables (CSV with BOM, English headers), ``summary.json``, a Chinese report, three PNG
figures, the data of the dashboard (``dashboard.json``, written by :mod:`eyetrack.dashboard`, which also
writes the standalone page), and the Excel workbook ``眼动数据.xlsx`` for later research
(:mod:`eyetrack.workbook`: every frame of the range in one row, and every metric table).

Positions are scene pixels, durations milliseconds, speeds pixels per second, pupil size the longer axis
of the fitted ellipse in pixels. Nothing is converted to degrees or millimetres: the scene camera's field
of view has never been measured, and the pupil's physical size is not validated.

When ``--objects`` points at a folder with ``detections.jsonl`` (written by :mod:`eyetrack.objects`), every
gaze sample is matched against the nearest detection in time and a fixation is taken as looking at an
object when most of its samples lie in that object's box; the per-object, per-class and transition tables
are written into the objects folder then. Detections made before the input was divided by 255 are not used.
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
from .objects import MATCH_US, current as detections_are_current, nearest_sample
from .recording import read_index

# 事件识别和统计的默认参数；页面的“重新计算”可以改最常用的几个（实施方案 5.2、十四）
PARAMS = {'radius_px': 50., 'min_fixation_ms': 100., 'gap_ms': 75., 'min_saccade_px': 20.,
          'peak_speed_min_px': 50., 'blink_min_ms': 40., 'blink_max_ms': 400., 'loss_max_ms': 2000.,
          'no_eyes_ms': 2000., 'window_s': 10., 'heatmap_sigma_px': 40.,
          'blink_fix_max_ms': 500., 'blink_fix_pupil': .7, 'blink_fix_jump_px': 100.,
          'saccade_max_ms': 150., 'saccade_min_valid': .5}
PARAM_ZH = {'radius_px': '注视离散度半径', 'min_fixation_ms': '最短注视时长', 'gap_ms': '注视内容许中断',
            'min_saccade_px': '最小扫视幅度', 'peak_speed_min_px': '峰值速度的最小扫视幅度',
            'blink_min_ms': '最短眨眼', 'blink_max_ms': '最长眨眼', 'loss_max_ms': '信号丢失上限',
            'no_eyes_ms': '未见眼睛下限', 'window_s': '时间窗', 'heatmap_sigma_px': '热力图高斯核',
            'blink_fix_max_ms': '疑似眨眼注视的时长上限', 'blink_fix_pupil': '疑似眨眼的瞳孔比例',
            'blink_fix_jump_px': '疑似眨眼的跳动距离', 'saccade_max_ms': '扫视时长上限（更长的间隔算不可观测）',
            'saccade_min_valid': '扫视内有注视点的采样点占比下限'}
# 注视和目标的判定：一段注视的采样点里，至少这么多个落在同一个目标的框里……
OBJECT_MIN_SAMPLES = 3
OBJECT_MIN_SHARE = .5      # ……并且占这段注视采样点的至少这个比例……
OBJECT_MIN_COVERAGE = .5   # ……同时至少这个比例的采样点在检测的时间窗内（否则是“没有检测结果”，不是“没看目标”）
OBJECT_RESULT_ZH = {'on': '看了这个目标', 'no_detection': '这段时间没有检测结果', 'not_in_a_box': '注视点不在任何检出目标的框里',
                    'few_hits': '落在同一个框里的采样点太少'}
# 数据质量的分档（实施方案 5.5）：好、一般、差；fps 是眼相机的实际帧率
LEVELS = (('gaze_valid_rate', .90, .70), ('pupil_rate', .90, .70), ('support_share', .80, .50), ('eye_fps', 100., 60.))
LEVEL_ZH = {'gaze_valid_rate': '注视有效率', 'pupil_rate': '瞳孔检出率', 'support_share': '标定范围内占比', 'eye_fps': '眼相机帧率'}
MAPPING_ZH = {'mapped_in_support': '标定范围内', 'extrapolated': '外推', 'out_of_scene': '出画'}
THUMB = 96            # 目标缩略图的边长（像素）
BLINK_WINDOW_MS = 50.  # 眨眼前、后这么久之内都要有检出的瞳孔


def shown_percent(value):
    """A rate for the report: '—' when there is none (a task segment without one valid gaze point has no
    support share, and until 2026-12-16 that stopped the report with a TypeError)."""
    return '—' if value is None else f'{value:.0%}'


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


def detect_saccades(fixations, samples, params, frames=None):
    """Between each pair of neighbouring fixations either a saccade or an unobservable gap.

    A saccade is the stretch between the last sample of one fixation and the first sample of the next,
    when it lasts at most ``saccade_max_ms`` and at least ``saccade_min_valid`` of the eye frames in it
    have a gaze point. ``frames`` is ``(every eye frame's time, whether it has a gaze point)``; without it
    every frame counts as having one. A longer stretch, or one whose gaze point is mostly missing — a
    blink, looking down, the mapping out of the picture — is a gap: the eye went from A to B, but the way
    is not in the data. (Until 2026-12-16 every such stretch counted as a saccade: on the card recording
    three "saccades" of 1.1–1.3 s held 77 % of the saccade time.) Peak speed is only given for saccades of
    at least ``peak_speed_min_px``: below that the sample noise dominates. Speeds come from pairs of usable
    samples at most 40 ms apart inside the stretch. Returns ``(saccades, gaps)``, each numbered from 1.
    """
    times = [s[0] for s in samples]
    out, gaps = [], []
    for k in range(len(fixations) - 1):
        a, b = fixations[k], fixations[k + 1]
        lo = bisect_right(times, a['end']); hi = bisect_right(times, b['start'])
        amplitude = math.hypot(b['x'] - a['x'], b['y'] - a['y'])
        if frames is None: valid = count = max(hi - lo, 1)
        else:
            i0, i1 = bisect_right(frames[0], a['end']), bisect_right(frames[0], b['start'])
            count = i1 - i0; valid = sum(frames[1][i0:i1])
        share = valid / count if count else 1.                 # no frame between the two: nothing missing
        record = {'start': a['end'], 'end': b['start'], 'amplitude': amplitude, 'from': a['id'], 'to': b['id'],
                  'valid_samples': valid, 'samples': count}
        if (b['start'] - a['end']) * 1000 <= params['saccade_max_ms'] and share >= params['saccade_min_valid']:
            out.append(record)
        else:
            gaps.append(record)
    for number, saccade in enumerate(out, 1):
        saccade['id'] = number
        peak = None
        if saccade['amplitude'] >= params['peak_speed_min_px']:
            for j in range(bisect_right(times, saccade['start']), bisect_right(times, saccade['end'])):
                if j == 0: continue
                dt = samples[j][0] - samples[j - 1][0]
                if 0 < dt <= .040:
                    speed = math.hypot(samples[j][1] - samples[j - 1][1], samples[j][2] - samples[j - 1][2]) / dt
                    peak = speed if peak is None else max(peak, speed)
        saccade['peak'] = peak
    for number, gap in enumerate(gaps, 1): gap['id'] = number
    return out, gaps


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


def covered_samples(times, detections):
    """For every eye frame whether a detection sample lies within ``MATCH_US`` of it: whether the detector
    had a say at that moment at all."""
    if not detections: return [False] * len(times)
    det_times = [d['t'] for d in detections]
    out = []
    for t in times:
        j = nearest_sample(det_times, t)
        out.append(j is not None and abs(det_times[j] - t) <= MATCH_US / 1e6)
    return out


def sample_objects(rows, times, detections):
    """For every gaze sample the object it lies in: the smallest box that holds the gaze point, in the
    detection sample nearest in time (at most ``MATCH_US`` away — the sample the overlay video takes its
    boxes from too). ``(object id, class)`` or None, one per row. This is what the Excel workbook notes
    beside every frame and what fixations are judged by."""
    if not detections: return [None] * len(rows)
    det_times = [d['t'] for d in detections]
    out = []
    for row, t in zip(rows, times):
        hit, area = None, None
        if row['gaze_ok']:
            j = nearest_sample(det_times, t)
            found = detections[j] if j is not None and abs(det_times[j] - t) <= MATCH_US / 1e6 else None
            if found:
                for box in found['boxes']:
                    x0, y0, x1, y1 = box['xyxy']
                    if x0 <= row['x'] <= x1 and y0 <= row['y'] <= y1:
                        this = (x1 - x0) * (y1 - y0)
                        if area is None or this < area: hit, area = (box['id'], box['class']), this
        out.append(hit)
    return out


def associate_objects(fixations, times, hits, covered=None):
    """The object each fixation looked at.

    A fixation is taken as looking at an object when its gaze point lay in that object's box for at
    least ``OBJECT_MIN_SAMPLES`` of its own samples and at least ``OBJECT_MIN_SHARE`` of them, while at
    least ``OBJECT_MIN_COVERAGE`` of its samples had a detection within ``MATCH_US`` (``covered``, from
    :func:`covered_samples`; None means every sample had). Until 2026-12-16 one sample inside any box was
    enough, and samples from outside the fixation were counted. Why a fixation got no object is kept in
    ``object_result``: ``no_detection`` (nothing was detected at the time — not the same as not looking
    at an object), ``not_in_a_box``, or ``few_hits``.
    """
    for fixation in fixations:
        lo, hi = bisect_left(times, fixation['start']), bisect_right(times, fixation['end'])     # its own samples, the first one included
        total = hi - lo
        seen = sum(1 for i in range(lo, hi) if covered is None or covered[i])
        votes = Counter(hit for hit in hits[lo:hi] if hit)
        best = votes.most_common(1)[0] if votes else (None, 0)
        fixation['object_samples'], fixation['object_hits'] = total, best[1]
        fixation['object_covered'] = round(seen / total, 3) if total else None
        fixation.pop('object_id', None); fixation.pop('object_class', None)
        if not total or seen < OBJECT_MIN_COVERAGE * total: result = 'no_detection'
        elif best[0] is None: result = 'not_in_a_box'
        elif best[1] < OBJECT_MIN_SAMPLES or best[1] < OBJECT_MIN_SHARE * total: result = 'few_hits'
        else:
            fixation['object_id'], fixation['object_class'] = best[0]; result = 'on'
        fixation['object_result'] = result


def sample_events(fixations, saccades, stretches, times, gaps=()):
    """Which fixation, saccade, pupil-less stretch and unobservable gap every sample belongs to: four
    lists, one entry per sample. A fixation takes the samples from its first to its last, the first one
    included; the saccade from one fixation to the next also takes the next fixation's first sample (the
    one it lands on); a stretch of rows without a pupil takes all the rows in it; a gap takes the rows
    up to the one the next fixation starts with. A sample can be in a fixation and in a stretch at the
    same time (a blink inside a fixation that was bridged), so all are given."""
    fixation_id, saccade_id, loss_id, gap_id = [None] * len(times), [None] * len(times), [None] * len(times), [None] * len(times)
    for f in fixations:
        for i in range(bisect_left(times, f['start']), bisect_right(times, f['end'])): fixation_id[i] = f['id']
    for s in saccades:
        for i in range(bisect_right(times, s['start']), bisect_right(times, s['end'])): saccade_id[i] = s['id']
    for number, s in enumerate(stretches, 1):
        for i in range(bisect_left(times, s['start']), bisect_right(times, s['end'])): loss_id[i] = number
    for gap in gaps:
        for i in range(bisect_right(times, gap['start']), bisect_left(times, gap['end'])): gap_id[i] = gap['id']
    return fixation_id, saccade_id, loss_id, gap_id


def event_name(fixation, saccade, loss, gap, valid, kinds):
    """The one event an eye frame belongs to, the way the CSV tables, the Excel workbook and the dashboard
    all name it. A frame without a gaze point goes by the pupil-less stretch it lies in (blink, loss,
    no_eyes); the others by the saccade, then the fixation, they are in; what is left goes by the
    stretch, then by the gap between two fixations. '' when the frame is nothing of the kind.
    (Until 2026-12-16 the CSV named only saccades and fixations, the workbook also blinks and losses.)"""
    stretch = kinds[loss - 1] if loss else ''
    if loss and not valid: return stretch
    return 'saccade' if saccade else 'fixation' if fixation else stretch if stretch else 'gap' if gap else ''


def sample_labels(rows, times, fixations, saccades, gaps, stretches):
    """For every eye frame ``(event, fixation id, saccade id, loss id, gap id)``: the same labels for
    every file."""
    fixation_id, saccade_id, loss_id, gap_id = sample_events(fixations, saccades, stretches, times, gaps)
    kinds = [s['kind'] for s in stretches]
    return [(event_name(fixation_id[i], saccade_id[i], loss_id[i], gap_id[i], rows[i]['gaze_ok'], kinds),
             fixation_id[i], saccade_id[i], loss_id[i], gap_id[i]) for i in range(len(rows))]


def object_tables(fixations, detections, size):
    """Per-object and per-class eye metrics, and how looking moved from one object to the next
    (实施方案 7.4). ``detections`` gives when each object was in view. 回看次数 counts the fixations that
    came back to an object after another fixation — on another object or on none; fixations that follow
    one another on the same object are not revisits."""
    seen, looked = {}, {}
    for d in detections:
        for box in d['boxes']:
            span = seen.setdefault(box['id'], [d['t'], d['t'], box['class'], Counter()])
            span[1] = max(span[1], d['t'])
            for name, count in (box.get('votes') or {}).items(): span[3][name] = max(span[3][name], count)
    order = [f for f in fixations if not f.get('blink_like')]
    last = None
    for f in order:
        object_id = f.get('object_id')
        if object_id is None: last = None; continue                        # the fixation before looked at no object
        row = looked.setdefault(object_id, {'id': object_id, 'class': f['object_class'], 'first_fix': f['start'],
                                             'count': 0, 'ms': 0., 'revisits': 0})
        row['count'] += 1; row['ms'] += (f['end'] - f['start']) * 1000
        row['first_fix'] = min(row['first_fix'], f['start'])
        row['revisits'] += row['count'] > 1 and last != object_id
        last = object_id
    total_ms = sum(f['end'] - f['start'] for f in order) * 1000
    rows_out = []
    for object_id, row in looked.items():
        visible = seen.get(object_id)
        votes = visible[3] if visible else Counter()
        rows_out.append({'id': object_id, 'class': row['class'],
                         'visible_ms': round((visible[1] - visible[0]) * 1000) if visible else None,
                         'first_seen_s': round(visible[0], 2) if visible else None,
                         'first_fix_s': round(row['first_fix'], 2), 'fixations': row['count'],
                         'fix_ms': round(row['ms']), 'share': round(row['ms'] / total_ms, 4) if total_ms else None,
                         'revisits': row['revisits'],
                         'class_votes': ', '.join(f'{name} {n}' for name, n in votes.most_common()) if len(votes) > 1 else ''})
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
    first scene frame. Returns ``(summary, fixations, saccades, gaps, stretches, windows, objects)``.
    A task segment without one usable gaze point gives empty tables and None for what cannot be
    measured — not an error."""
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
        lo = bisect_left(starts, fixation['start']); hi = bisect_right(starts, fixation['end'])
        span = [inside[i] for i in range(lo, hi)]
        fixation['support_share'] = round(sum(span) / len(span), 3) if span else None
    saccades, gaps = detect_saccades(kept, usable, params, (times, [r['gaze_ok'] for r in rows]))
    stretches = stretches_without_pupil(rows, times, params)
    covered = covered_samples(times, detections) if detections else None
    if detections: associate_objects(kept, times, sample_objects(rows, times, detections), covered)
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
        # 两个注视之间不可观测的间隔：不是扫视，单独报
        'gaps': {'count': len(gaps), 'total_s': round(sum(g['end'] - g['start'] for g in gaps), 3)},
    }
    summary['quality']['levels'] = {key: level(key, summary['quality'][key]) for key, _, _ in LEVELS}
    windows = windows_table(times, rows, kept, saccades, stretches, params)
    objects = None
    if detections:
        table, classes, transitions = object_tables(kept, detections, size)
        # 没有落到目标上的注视时间，按原因分开：没有检测结果不等于没看目标
        elsewhere = Counter(f.get('object_result', 'on') for f in kept if f.get('object_id') is None)
        objects = {'rows': table, 'classes': classes, 'transitions': transitions,
                   'objects_seen': len({b['id'] for d in detections for b in d['boxes']}),
                   'objects_looked': len(table),
                   'time_share': round(sum(r['fix_ms'] or 0 for r in table) / fix_ms, 4) if table and fix_ms else 0.,
                   'coverage': round(sum(c for c, r in zip(covered, rows) if r['gaze_ok']) / gaze_ok, 3) if covered and gaze_ok else None,
                   'elsewhere': {kind: round(sum((f['end'] - f['start']) * 1000 for f in kept if f.get('object_id') is None
                                                 and f.get('object_result', 'on') == kind)) for kind in elsewhere}}
    return summary, fixations, saccades, gaps, stretches, windows, objects


def write_tables(output, summary, fixations, saccades, gaps, stretches, windows, rows, times, objects, hits=None):
    """The CSV files and the Chinese report. CSV headers are English, the files carry a BOM so that Excel
    opens them directly; the names and definitions live in the report and in ``summary.json``. ``hits`` is
    what :func:`sample_objects` found per sample (None without object detection)."""
    def csv_write(name, header, rows_out):
        output.mkdir(parents=True, exist_ok=True)
        with (output / name).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f); writer.writerow(header); writer.writerows(rows_out)
    csv_write('fixations.csv', ('id', 'start_s', 'end_s', 'duration_ms', 'x_px', 'y_px', 'rms_px', 'n_samples', 'support_share', 'suspected_blink',
                                'object_id', 'object_class', 'object_hits', 'object_samples', 'object_covered', 'object_result'),
              [(f['id'], round(f['start'], 3), round(f['end'], 3), round((f['end'] - f['start']) * 1000), round(f['x'], 1), round(f['y'], 1),
                round(f['rms'], 1), f['n'], f.get('support_share') if f.get('support_share') is not None else '', int(f['blink_like']),
                f.get('object_id', ''), f.get('object_class', ''), f.get('object_hits', ''), f.get('object_samples', ''),
                f.get('object_covered') if f.get('object_covered') is not None else '', f.get('object_result', '')) for f in fixations])
    csv_write('saccades.csv', ('id', 'start_s', 'end_s', 'duration_ms', 'amplitude_px', 'peak_speed_px_s', 'from_fixation', 'to_fixation',
                               'valid_samples', 'samples'),
              [(s['id'], round(s['start'], 3), round(s['end'], 3), round((s['end'] - s['start']) * 1000), round(s['amplitude'], 1),
                round(s['peak']) if s['peak'] is not None else '', s['from'], s['to'], s['valid_samples'], s['samples']) for s in saccades])
    csv_write('gaps.csv', ('id', 'start_s', 'end_s', 'duration_ms', 'from_fixation', 'to_fixation', 'valid_samples', 'samples'),
              [(g['id'], round(g['start'], 3), round(g['end'], 3), round((g['end'] - g['start']) * 1000), g['from'], g['to'],
                g['valid_samples'], g['samples']) for g in gaps])
    csv_write('blinks.csv', ('kind', 'start_s', 'end_s', 'duration_ms'),
              [(s['kind'], round(s['start'], 3), round(s['end'], 3), round(s['ms'])) for s in stretches])
    csv_write('windows.csv', ('start_s', 'end_s', 'fixation_count', 'mean_fixation_ms', 'saccade_count', 'blink_count', 'pupil_mean_px', 'gaze_valid_share'),
              [(w['start'], w['end'], w['fixations'], w['mean_fixation_ms'] or '', w['saccades'], w['blinks'], w['pupil_mean_px'] or '', w['gaze_valid_share'] if w['gaze_valid_share'] is not None else '') for w in windows])
    labels = sample_labels(rows, times, fixations, saccades, gaps, stretches)
    csv_write('gaze_events.csv', ('eye_frame', 't_s', 'host_batch_us', 'status_2d', 'mapping_status', 'x_scene_px', 'y_scene_px',
                                  'speed_px_s', 'pupil_axis_px', 'event', 'fixation_id', 'saccade_id', 'loss_id', 'gap_id',
                                  'object_id', 'object_class'),
              [(r.get('eye_frame', i + 1), round(t, 4), r.get('host_us', ''), r['status_2d'], r['mapping_status'],
                round(r['x'], 1) if r['gaze_ok'] else '', round(r['y'], 1) if r['gaze_ok'] else '',
                round(r['speed']) if r.get('speed') is not None else '',
                round(r['pupil'], 1) if r['pupil'] is not None else '', *labels[i],
                hit[0] if hit else '', hit[1] if hit else '')
               for i, ((r, t), hit) in enumerate(zip(zip(rows, times), hits or [None] * len(rows)))])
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
        shown = shown_percent(value) if key in ('pupil_rate', 'gaze_valid_rate', 'support_share') else num(value)
        grade = q['levels'].get(key, '')
        grade = {'ok': '好', 'mid': '一般', 'bad': '差'}.get(grade, '—')
        lines.append(f'| {name} | {shown} | {grade} |')
    if not f['count']:
        lines += ['', '**这一段没有识别出注视。** 多半是这一段里没有几个有效的注视点（看上面的注视有效率和标定范围内占比），'
                  '也可能是任务段太短或范围取错了。下面的指标多数为空。']
    lines += ['', '## 注视', '', f"- {f['count']} 次（每分钟 {num(f['per_minute'])} 次）；平均 {num(f['mean_ms'])} 毫秒，中位 {num(f['median_ms'])} 毫秒，"
              f"标准差 {num(f['std_ms'])} 毫秒，最长 {num(f['max_ms'], digits=0)} 毫秒。",
              f"- 注视总时长 {num(f['total_s'], ' 秒', 2)}，占这段的 {f['time_share']:.0%}。" if f['time_share'] is not None else '- 没有识别出注视。',
              f"- 另有 {f['blink_like']} 个极短的“注视”被标为疑似眨眼，没有计入。" if f['blink_like'] else '',
              '', '## 扫视', '', f"- {s['count']} 次（每分钟 {num(s['per_minute'])} 次）；幅度平均 {num(s['mean_amplitude_px'])} 像素、中位 {num(s['median_amplitude_px'])} 像素；平均时长 {num(s['mean_ms'], digits=0)} 毫秒。",
              f"- 峰值速度（幅度 ≥ {summary['params']['peak_speed_min_px']:g} 像素的扫视）：中位 {num(s['peak_median'], digits=0)} 像素/秒，最大 {num(s['peak_max'], digits=0)} 像素/秒。",
              f"- 扫视路径总长 {num(s['path_px'], digits=0)} 像素；路径效率 {s['efficiency'] if s['efficiency'] is not None else '—'}（首尾直线距离除以路径总长，1 为一直走过去）。"]
    if summary['gaps']['count']:
        lines += [f"- 另有 {summary['gaps']['count']} 段两个注视之间的间隔不算扫视（超过 {summary['params']['saccade_max_ms']:g} 毫秒，"
                  f"或者多数采样点没有注视点），共 {summary['gaps']['total_s']:g} 秒。眨眼、低头、出画时眼睛怎么动的，数据里没有；"
                  '这些间隔在 gaps.csv 和 Excel 的“不可观测间隔”表里。']
    lines += ['', '## 眨眼（疑似）', '', f"- {b['count']} 次（每分钟 {num(b['per_minute'])} 次）；时长平均 {num(b['mean_ms'], digits=0)} 毫秒，中位 {num(b['median_ms'], digits=0)} 毫秒。",
              '- 眨眼按“瞳孔短暂消失”数出，没有和眼睑图像核对过；低头、遮挡也会造成短暂消失。星瞳对同样的指标也只作采集质量使用。']
    lines += ['', '## 瞳孔', '', f"- 大小（椭圆长轴）：平均 {num(p['mean_px'])} 像素，中位 {num(p['median_px'])} 像素，标准差 {num(p['std_px'])} 像素。",
              '- 二维椭圆的像素长度，受拍摄角度、眼睑遮挡和光线影响；自然环境里光线变化大，解释要谨慎。']
    if b['per_minute'] is not None and b['per_minute'] > 40:
        lines += ['- **眨眼率明显偏高**（安静时一般每分钟 10–20 次）：低头、遮挡或检测丢失也会造成瞳孔短暂消失，被计进了眨眼。'
                  '看时间轴图里这些片段对应的环境，解释时把这一段的数据当作参考。']
    if objects:
        lines += ['', '## 目标兴趣', '',
                  f"- 一段注视算看了某个目标，要有至少 {OBJECT_MIN_SAMPLES} 个采样点、并且过半的采样点落在它的框里。",
                  f"- 检出目标 {objects['objects_seen']} 个，其中被注视过 {objects['objects_looked']} 个；"
                  f"落在目标里的注视时间占全部注视时间的 {objects['time_share']:.0%}。",
                  f"- 这一段里，有检测结果的时间占有效注视点的 {shown_percent(objects.get('coverage'))}；没有检测到的时候不判断看没看目标。"]
        elsewhere = [(OBJECT_RESULT_ZH[kind], ms) for kind, ms in (objects.get('elsewhere') or {}).items() if ms]
        if elsewhere:
            lines.append('- 没有落到目标上的注视时间：' + '，'.join(f'{text} {ms} 毫秒' for text, ms in elsewhere) + '。')
        lines += ['', '| 目标 | 类别 | 首次注视（秒） | 注视次数 | 注视时长（毫秒） | 占比 | 回看次数 | 检测器给过的类别 |', '|---|---|---|---|---|---|---|---|']
        for row in objects['rows'][:20]:
            lines.append(f"| #{row['id']} | {row['class']} | {row['first_fix_s']} | {row['fixations']} | {row['fix_ms']} | "
                         f"{row['share']:.0%} | {row['revisits']} | {row.get('class_votes') or ''} |")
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
    ignored = None
    if objects:
        path = Path(objects) / 'detections.jsonl'
        if path.is_file() and not detections_are_current(objects):
            # 结果在，但是旧版的程序做出来的（输入没有除以 255）：几乎每个框都是错的，不能用
            ignored = '目标检测的结果来自旧版的程序，不能用，这次没有做目标兴趣。重新做一次目标检测（在控制台里是重新点“分析录像”）。'
            print(ignored, flush=True)
        elif path.is_file():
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
    summary, fixations, saccades, gaps, stretches, windows, object_tables_made = core(rows, times, size, params, calibration, detections)
    hits = sample_objects(rows, times, detections) if detections else None
    objects_dir = Path(objects) if objects else None
    written_objects = None
    if object_tables_made is not None and objects_dir is not None:
        written_objects = write_object_files(objects_dir, object_tables_made, fixations, detections, recording)
    summary['objects'] = {'seen': object_tables_made['objects_seen'], 'looked': object_tables_made['objects_looked'],
                          'time_share': object_tables_made['time_share']} if object_tables_made else None
    summary['objects_ignored'] = ignored
    kept_fix = [f for f in fixations if not f['blink_like']]
    text = write_tables(output, summary, fixations, saccades, gaps, stretches, windows, rows, times, object_tables_made, hits)
    (output / '眼动指标报告.md').write_text(text, encoding='utf8')
    figures = dashboard.write_figures(output, rows, times, kept_fix, saccades, gaps, stretches, middle, params)
    thumbs = {str(object_id): dashboard.data_url_image(objects_dir / name) for object_id, name in
              sorted((written_objects or {}).get('thumbs', {}).items())} if objects_dir is not None else {}
    dashboard_data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times, figures,
                                     object_tables_made, thumbs, name=Path(recording).name)
    # The Excel workbook (every frame and every metric table). When it fails, the rest stands: the page
    # then has no export button and the log says why.
    try:
        scene_numbers = [s.frame for s in scenes]
        latest = np.searchsorted(scene_times, times, side='right') - 1        # the scene frame shown when each eye frame came
        scene_of = [scene_numbers[k] if k >= 0 else None for k in latest]
        workbook.write(output / workbook.NAME, name=Path(recording).name, summary=summary, fixations=fixations, saccades=saccades,
                       gaps=gaps, stretches=stretches, windows=windows, rows=rows, times=times, scene_of=scene_of,
                       hits=hits, objects=object_tables_made)
        dashboard_data['excel'] = workbook.NAME
    except Exception as error:
        print(f'Excel 工作簿没有写成（其余结果不受影响）：{type(error).__name__}: {error}', flush=True)
    dashboard.write_dashboard(output, dashboard_data)
    summary['compute_seconds'] = round(time.perf_counter() - began, 2)
    print(json.dumps({'output': str(output), 'fixations': summary['fixations']['count'], 'saccades': summary['saccades']['count'],
                      'gaps': summary['gaps']['count'], 'blinks': summary['blinks']['count'],
                      'gaze_valid_rate': summary['quality']['gaze_valid_rate']}, ensure_ascii=False))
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
