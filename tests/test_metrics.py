"""The metrics step on eye samples made to a known plan: fixations, saccades, suspected blinks, signal
loss, the aggregated numbers, and the tables the command writes."""
import json
import math

import numpy as np
import pytest

from eyetrack.metrics import (PARAMS, associate_objects, core, detect_saccades, group_fixations, level,
                              mark_blink_fixations, merge_small_jumps, nine_grid, stretches_without_pupil)

H = 1 / 120                       # one eye frame at 123 fps, rounded


def build(segments, size=(1920, 1080)):
    """Rows for a run of segments: ('fix', seconds, x, y), ('sac', seconds, x0, y0, x1, y1),
    ('blink', seconds), ('out', seconds) — pupil seen, gaze point outside the scene."""
    rows = []
    moment = 0.
    for segment in segments:
        kind, seconds = segment[0], segment[1]
        steps = max(1, round(seconds / H))
        for k in range(steps):
            if kind == 'fix':
                x, y = segment[2] + np.random.default_rng(k).normal(0, 2), segment[3] + np.random.default_rng(k).normal(0, 2)
                rows.append({'t': moment + k * H, 'status_2d': 'valid', 'pupil_ok': True, 'gaze_ok': True, 'mapping_status': 'mapped_in_support',
                             'x': float(x), 'y': float(y), 'pupil': 60.})
            elif kind == 'sac':
                share = k / max(1, steps - 1)
                rows.append({'t': moment + k * H, 'status_2d': 'valid', 'pupil_ok': True, 'gaze_ok': True, 'mapping_status': 'extrapolated',
                             'x': float(segment[2] + (segment[4] - segment[2]) * share),
                             'y': float(segment[3] + (segment[5] - segment[3]) * share), 'pupil': 60.})
            elif kind == 'blink':
                rows.append({'t': moment + k * H, 'status_2d': 'low_confidence', 'pupil_ok': False, 'gaze_ok': False, 'mapping_status': 'low_confidence',
                             'x': None, 'y': None, 'pupil': None})
            else:
                rows.append({'t': moment + k * H, 'status_2d': 'valid', 'pupil_ok': True, 'gaze_ok': False, 'mapping_status': 'out_of_scene',
                             'x': None, 'y': None, 'pupil': 60.})
        moment += steps * H
    times = [row['t'] for row in rows]
    return rows, times


PLAN = [('fix', 1.0, 500, 400), ('sac', 0.1, 500, 400, 800, 400), ('fix', 0.5, 800, 400),
        ('blink', 0.1), ('fix', 0.5, 800, 400), ('sac', 0.1, 800, 400, 500, 400), ('fix', 0.4, 500, 400),
        ('blink', 0.6), ('fix', 0.4, 500, 400), ('blink', 2.5), ('fix', 0.3, 500, 400)]


def test_a_known_plan_gives_the_known_fixations_saccades_and_blinks():
    rows, times = build(PLAN)
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    durations = [f[-1][0] - f[0][0] for f in found]
    assert len(found) == 6                                        # every blink splits the runs; nothing is merged across a blink
    assert durations[0] == pytest.approx(1.0, abs=.05) and durations[1] == pytest.approx(.5, abs=.05)
    centres = [tuple(np.mean([p[1:3] for p in f], 0)) for f in found]
    assert all(math.hypot(c[0] - (500 if k in (0, 3, 4, 5) else 800), c[1] - 400) < 5 for k, c in enumerate(centres))
    records = [dict(id=k + 1, **{'start': f[0][0], 'end': f[-1][0], 'x': centres[k][0], 'y': centres[k][1],
                                 'rms': 2., 'n': len(f), 'pupil': 60.}) for k, f in enumerate(found)]
    marked = mark_blink_fixations([dict(r) for r in records], PARAMS, 60.)
    assert not any(f['blink_like'] for f in marked)               # nobody here has a small pupil
    saccades = detect_saccades([dict(r) for r in records], usable, PARAMS)
    assert len(saccades) == 5
    assert saccades[0]['amplitude'] == pytest.approx(300, abs=6) and saccades[0]['peak'] and saccades[0]['peak'] > 1000
    assert saccades[1]['peak'] is None                            # the tiny move over the blink gets no peak speed
    stretches = stretches_without_pupil(rows, times, PARAMS)
    kinds = [(s['kind'], round(s['ms'])) for s in stretches]
    assert [k for k, _ in kinds if k == 'blink'] == ['blink']           # 0.1 s
    assert all(90 <= ms <= 130 for kind, ms in kinds if kind == 'blink')
    assert any(kind == 'loss' and 500 <= ms <= 700 for kind, ms in kinds)      # 0.6 s
    assert any(kind == 'no_eyes' and ms > 2000 for kind, ms in kinds)          # 2.5 s


def test_a_gap_inside_a_fixation_does_not_end_it():
    rows, times = build([('fix', .4, 500, 400), ('blink', .06), ('fix', .4, 500, 400)])
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    assert len(found) == 1 and found[0][-1][0] - found[0][0][0] > .7     # the 60 ms gap is bridged


def test_two_fixations_that_barely_move_are_merged():
    f1 = [(0.00, 500., 400., 60.), (0.01, 501., 400., 60.)]
    between = [(0.02, 505., 400., 60.), (0.03, 509., 400., 60.)]
    f2 = [(0.04, 512., 400., 60.), (0.05, 512., 400., 60.)]
    usable = f1 + between + f2
    found = [f1, f2]
    assert len(merge_small_jumps(found, PARAMS['min_saccade_px'], usable)) == 1
    f1 = [(0.00, 500., 400., 60.), (0.01, 501., 400., 60.)]
    f2 = [(0.04, 512., 400., 60.), (0.05, 512., 400., 60.)]
    assert len(merge_small_jumps([f1, f2], PARAMS['min_saccade_px'], f1 + f2)) == 2     # nothing sampled between: no merge


def test_two_runs_of_the_same_place_are_not_merged_across_a_blink():
    rows, times = build([('fix', .3, 500, 400), ('blink', .3), ('fix', .3, 500, 400)])
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    assert len(merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)) == 2


def test_a_very_short_small_pupil_fixation_that_jumps_away_and_back_is_marked():
    rows, times = build([('fix', .5, 500, 400), ('sac', .1, 500, 400, 900, 400), ('fix', .2, 900, 400, ),
                         ('sac', .1, 900, 400, 500, 400), ('fix', .5, 500, 400)])
    for row in rows:
        if 0.6 < row['t'] < 0.8: row['pupil'] = 30.                  # much smaller than usual, like a closing eye
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    records = [dict(id=k + 1, start=f[0][0], end=f[-1][0], **{'x': float(np.mean([p[1:3] for p in f], 0)[0]),
                     'y': float(np.mean([p[1:3] for p in f], 0)[1]), 'rms': 2., 'n': len(f),
                     'pupil': float(np.median([p[3] for p in f]))}) for k, f in enumerate(found)]
    marked = mark_blink_fixations(records, PARAMS, 60.)
    middle = [f for f in marked if abs((f['end'] - f['start']) - 0.2) < .05][0]
    assert middle['blink_like']
    assert not marked[0]['blink_like'] and not marked[-1]['blink_like']


def test_core_aggregates_the_plan():
    rows, times = build(PLAN)
    summary, fixations, saccades, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {})
    assert summary['duration_s'] == pytest.approx(times[-1], abs=.02)
    assert summary['quality']['eye_fps'] == pytest.approx(120, abs=3)
    assert summary['quality']['pupil_rate'] == pytest.approx(1 - (0.1 + 0.6 + 2.5) / times[-1], abs=.02)
    assert summary['quality']['gaze_valid_rate'] == pytest.approx(summary['quality']['pupil_rate'], abs=.01)
    assert summary['quality']['levels']['pupil_rate'] == 'bad'          # 3.2 s of the 6.5 s have no pupil
    assert summary['fixations']['count'] == 6 and summary['fixations']['blink_like'] == 0
    assert summary['saccades']['count'] == 5 and summary['saccades']['efficiency'] is not None
    assert summary['blinks']['count'] == 1 and summary['blinks']['mean_ms'] == pytest.approx(100, abs=15)
    assert len(summary['sensitivity']) == 9
    assert summary['range_s'][0] == pytest.approx(0, abs=.02)
    assert windows and windows[0]['start'] == 0
    assert len(windows) == math.ceil(times[-1] / PARAMS['window_s'])
    # 事件表互相咬合：每个扫视夹在两个注视之间
    for before, saccade, after in zip(fixations, saccades, fixations[1:]):
        assert saccade['start'] == before['end'] and saccade['end'] == after['start']
    assert all(f.get('support_share') is not None for f in fixations)


def test_objects_are_attached_to_fixations_and_counted():
    rows, times = build([('fix', .5, 500, 400), ('sac', .1, 500, 400, 1000, 400), ('fix', .7, 1000, 400)])
    detections = [{'t': r['t'], 'boxes': [{'id': 1 if r['x'] < 700 else 2, 'class': 'bottle', 'conf': .8, 'xyxy': [0, 0, 640, 640] if r['x'] < 700 else [700, 100, 1300, 700]}]}
                  for r in rows if r['gaze_ok']]
    summary, fixations, saccades, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {}, detections)
    assert [f['object_id'] for f in fixations if not f['blink_like']] == [1, 2]
    assert objects['rows'][0]['fixations'] == 1 and objects['rows'][0]['id'] == 2      # looked longer: first in the table
    assert objects['rows'][0]['revisits'] == 0 and objects['rows'][0]['share'] == pytest.approx(.7 / 1.2, abs=.02)
    assert objects['transitions'] and objects['transitions'][0] == {'from': 1, 'to': 2, 'count': 1}
    assert objects['time_share'] == pytest.approx(1.0, abs=.01)
    assert objects['objects_looked'] == 2 and objects['objects_seen'] == 2


def test_association_takes_the_smallest_box_and_ignores_far_detections():
    rows = [{'t': 1.0, 'status_2d': 'valid', 'pupil_ok': True, 'gaze_ok': True, 'mapping_status': 'mapped_in_support', 'x': 100., 'y': 100., 'pupil': 60.}]
    times = [1.0]
    detections = [{'t': 0.98, 'boxes': [{'id': 1, 'class': 'person', 'conf': .9, 'xyxy': [0, 0, 1900, 1000]},
                                        {'id': 2, 'class': 'cup', 'conf': .8, 'xyxy': [50, 50, 200, 200]}]}]
    fixations = [{'id': 1, 'start': 1.0, 'end': 1.2, 'blink_like': False}]
    associate_objects(fixations, rows, times, detections)
    assert fixations[0]['object_id'] == 2                          # the cup, not the person that also holds it
    fixations[0]['start'] = 1.5
    del fixations[0]['object_id']
    associate_objects(fixations, rows, times, detections)
    assert 'object_id' not in fixations[0]                         # the detection is 0.6 s away: too far


def test_nine_grid_and_level_thresholds():
    fixations = [{'x': 100, 'y': 100, 'start': 0, 'end': 1}, {'x': 1800, 'y': 1000, 'start': 0, 'end': 3}]
    assert nine_grid(fixations, (1920, 1080))[0] == pytest.approx(.25) and nine_grid(fixations, (1920, 1080))[8] == pytest.approx(.75)
    assert nine_grid([], (1920, 1080)) == [None] * 9
    assert level('gaze_valid_rate', .95) == 'ok' and level('gaze_valid_rate', .8) == 'mid' and level('gaze_valid_rate', .1) == 'bad'
    assert level('gaze_valid_rate', None) == ''


def test_command_line_writes_the_files(tmp_path, monkeypatch):
    """The tables and the report, written the way the command writes them; the core is fed directly,
    because faking a whole recording (indexes and hashes) would test the faking, not the writing."""
    from eyetrack import metrics
    rows, times = build([('fix', .6, 500, 400), ('sac', .1, 500, 400, 800, 400), ('fix', .6, 800, 400), ('blink', .08), ('fix', .4, 800, 400)])
    output = tmp_path / 'metrics'
    params = dict(PARAMS)
    calibration = {'method_zh': '卡片标定', 'fit_points': 8, 'in_sample': 4., 'cross_validated': 9., 'held_out': 11.}
    summary, fixations, saccades, stretches, windows, objects = metrics.core(rows, times, (1920., 1080.), params, calibration)
    text = metrics.write_tables(output, summary, fixations, saccades, stretches, windows, rows, times, None)
    (output / '眼动指标报告.md').write_text(text, encoding='utf8')
    assert (output / 'fixations.csv').read_text(encoding='utf-8-sig').startswith('id,start_s')
    assert (output / 'saccades.csv').is_file() and (output / 'blinks.csv').is_file()
    events = (output / 'gaze_events.csv').read_text(encoding='utf-8-sig').splitlines()
    assert events[0].startswith('eye_frame,t_s') and len(events) == len(rows) + 1
    assert 'fixation 1' in '\n'.join(events)
    assert (output / 'windows.csv').is_file() and (output / 'metrics_overview.csv').is_file()
    saved = json.loads((output / 'summary.json').read_text(encoding='utf8'))
    assert saved['calibration']['fit_points'] == 8 and saved['param_zh']['radius_px']
    assert '## 注视' in text and '阈值' in text
