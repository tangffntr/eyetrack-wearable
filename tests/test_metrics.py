"""The metrics step on eye samples made to a known plan: fixations, saccades, unobservable gaps, suspected
blinks, signal loss, the aggregated numbers, the tables the command writes, and how a fixation is judged to
be on an object."""
import json
import math
from collections import Counter

import numpy as np
import pytest

from eyetrack.metrics import (OBJECT_MIN_SAMPLES, PARAMS, associate_objects, core, covered_samples, detect_saccades,
                              group_fixations, level, mark_blink_fixations, merge_small_jumps, nine_grid, object_tables,
                              pupil_size, sample_events, sample_labels, sample_objects, stretches_without_pupil)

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


def stare(seconds, x, y, start=0., step=H):
    """The rows of one steady gaze at ``(x, y)``."""
    return [{'t': start + k * step, 'status_2d': 'valid', 'pupil_ok': True, 'gaze_ok': True, 'mapping_status': 'mapped_in_support',
             'x': float(x), 'y': float(y), 'pupil': 60.} for k in range(max(1, round(seconds / step)))]


def valid_of(rows, times):
    """What ``detect_saccades`` wants to know about every frame: the times and whether each has a gaze point."""
    return times, [row['gaze_ok'] for row in rows]


PLAN = [('fix', 1.0, 500, 400), ('sac', 0.1, 500, 400, 800, 400), ('fix', 0.5, 800, 400),
        ('blink', 0.1), ('fix', 0.5, 800, 400), ('sac', 0.1, 800, 400, 500, 400), ('fix', 0.4, 500, 400),
        ('blink', 0.6), ('fix', 0.4, 500, 400), ('blink', 2.5), ('fix', 0.3, 500, 400)]


def records_of(found):
    centres = [tuple(np.mean([p[1:3] for p in f], 0)) for f in found]
    return [dict(id=k + 1, **{'start': f[0][0], 'end': f[-1][0], 'x': centres[k][0], 'y': centres[k][1], 'rms': 2., 'n': len(f), 'pupil': 60.})
            for k, f in enumerate(found)]


def test_a_known_plan_gives_the_known_fixations_saccades_gaps_and_blinks():
    rows, times = build(PLAN)
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    durations = [f[-1][0] - f[0][0] for f in found]
    assert len(found) == 6                                        # every blink splits the runs; nothing is merged across a blink
    assert durations[0] == pytest.approx(1.0, abs=.05) and durations[1] == pytest.approx(.5, abs=.05)
    centres = [tuple(np.mean([p[1:3] for p in f], 0)) for f in found]
    assert all(math.hypot(c[0] - (500 if k in (0, 3, 4, 5) else 800), c[1] - 400) < 5 for k, c in enumerate(centres))
    records = records_of(found)
    marked = mark_blink_fixations([dict(r) for r in records], PARAMS, 60.)
    assert not any(f['blink_like'] for f in marked)               # nobody here has a small pupil
    saccades, gaps = detect_saccades(records, usable, PARAMS, valid_of(rows, times))
    assert len(saccades) == 2 and len(gaps) == 3                   # the two eye movements are saccades; what lies across a blink is not
    assert saccades[0]['amplitude'] == pytest.approx(300, abs=6) and saccades[0]['peak'] and saccades[0]['peak'] > 1000
    assert saccades[1]['amplitude'] == pytest.approx(300, abs=6)   # the way back
    assert [s['id'] for s in saccades] == [1, 2] and [g['id'] for g in gaps] == [1, 2, 3]
    assert gaps[0]['valid_samples'] == 1 and gaps[0]['samples'] > 10     # the 100 ms blink: no frame with a gaze point but the one the next fixation starts with
    assert [(g['from'], g['to']) for g in gaps] == [(2, 3), (4, 5), (5, 6)] and [(s['from'], s['to']) for s in saccades] == [(1, 2), (3, 4)]
    # without knowing which frames have a gaze point, only the length decides: the 100 ms blink then counts as a saccade
    short = detect_saccades(records, usable, PARAMS)
    assert len(short[0]) == 3 and len(short[1]) == 2
    stretches = stretches_without_pupil(rows, times, PARAMS)
    kinds = [(s['kind'], round(s['ms'])) for s in stretches]
    assert [k for k, _ in kinds if k == 'blink'] == ['blink']           # 0.1 s
    assert all(90 <= ms <= 130 for kind, ms in kinds if kind == 'blink')
    assert any(kind == 'loss' and 500 <= ms <= 700 for kind, ms in kinds)      # 0.6 s
    assert any(kind == 'no_eyes' and ms > 2000 for kind, ms in kinds)          # 2.5 s


def test_a_long_stretch_without_gaze_points_is_a_gap_not_a_saccade():
    """On the card recording the longest "saccade" used to last 1.3 s, 157 of its 159 frames without a gaze point."""
    rows, times = build([('fix', .5, 500, 400), ('out', 1.2), ('fix', .5, 900, 600)])
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    saccades, gaps = detect_saccades(records_of(found), usable, PARAMS, valid_of(rows, times))
    assert saccades == [] and len(gaps) == 1
    assert gaps[0]['valid_samples'] == 1 and gaps[0]['samples'] > 140     # only the frame the second fixation starts with
    # a stretch of the right length whose gaze point is mostly missing is a gap too
    rows, times = build([('fix', .5, 500, 400), ('sac', .02, 500, 400, 560, 400), ('blink', .06), ('sac', .02, 560, 400, 900, 600), ('fix', .5, 900, 600)])
    usable = [(r['t'], r['x'], r['y'], r['pupil']) for r in rows if r['gaze_ok']]
    found = merge_small_jumps(group_fixations(usable, PARAMS), PARAMS['min_saccade_px'], usable)
    saccades, gaps = detect_saccades(records_of(found), usable, PARAMS, valid_of(rows, times))
    assert len(found) == 2 and saccades == [] and len(gaps) == 1            # 100 ms, with a blink in the middle of them
    assert gaps[0]['valid_samples'] < gaps[0]['samples'] / 2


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
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {})
    assert summary['duration_s'] == pytest.approx(times[-1], abs=.02)
    assert summary['quality']['eye_fps'] == pytest.approx(120, abs=3)
    assert summary['quality']['pupil_rate'] == pytest.approx(1 - (0.1 + 0.6 + 2.5) / times[-1], abs=.02)
    assert summary['quality']['gaze_valid_rate'] == pytest.approx(summary['quality']['pupil_rate'], abs=.01)
    assert summary['quality']['levels']['pupil_rate'] == 'bad'          # 3.2 s of the 6.5 s have no pupil
    assert summary['fixations']['count'] == 6 and summary['fixations']['blink_like'] == 0
    assert summary['saccades']['count'] == 2 and summary['saccades']['efficiency'] is not None
    assert summary['gaps']['count'] == 3 and summary['gaps']['total_s'] == pytest.approx(3.2, abs=.1)
    assert summary['blinks']['count'] == 1 and summary['blinks']['mean_ms'] == pytest.approx(100, abs=15)
    assert len(summary['sensitivity']) == 9
    assert summary['range_s'][0] == pytest.approx(0, abs=.02)
    assert windows and windows[0]['start'] == 0
    assert len(windows) == math.ceil(times[-1] / PARAMS['window_s'])
    # 事件表互相咬合：每两个相邻注视之间恰好是一个扫视或一个间隔，起止和两端的注视对上
    assert len(saccades) + len(gaps) == len(fixations) - 1
    for stretch in saccades + gaps:
        before, after = fixations[stretch['from'] - 1], fixations[stretch['to'] - 1]
        assert stretch['start'] == before['end'] and stretch['end'] == after['start'] and stretch['to'] == stretch['from'] + 1
    assert all(0 < f['support_share'] <= 1 for f in fixations)            # counted over the fixation's own frames, its first one included


def test_objects_are_attached_to_fixations_and_counted():
    rows, times = build([('fix', .5, 500, 400), ('sac', .1, 500, 400, 1000, 400), ('fix', .7, 1000, 400)])
    detections = [{'t': r['t'], 'boxes': [{'id': 1 if r['x'] < 700 else 2, 'class': 'bottle', 'conf': .8, 'xyxy': [0, 0, 640, 640] if r['x'] < 700 else [700, 100, 1300, 700]}]}
                  for r in rows if r['gaze_ok']]
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {}, detections)
    assert [f['object_id'] for f in fixations if not f['blink_like']] == [1, 2]
    assert all(f['object_result'] == 'on' for f in fixations) and objects['coverage'] == 1. and objects['elsewhere'] == {}
    assert objects['rows'][0]['fixations'] == 1 and objects['rows'][0]['id'] == 2      # looked longer: first in the table
    assert objects['rows'][0]['revisits'] == 0 and objects['rows'][0]['share'] == pytest.approx(.7 / 1.2, abs=.02)
    assert objects['transitions'] and objects['transitions'][0] == {'from': 1, 'to': 2, 'count': 1}
    assert objects['time_share'] == pytest.approx(1.0, abs=.01)
    assert objects['objects_looked'] == 2 and objects['objects_seen'] == 2


def test_association_takes_the_smallest_box_and_ignores_far_detections():
    rows = stare(.04, 100, 100, start=1.0)                              # five samples, all on the cup
    times = [r['t'] for r in rows]
    detections = [{'t': r['t'] - .02, 'boxes': [{'id': 1, 'class': 'person', 'conf': .9, 'xyxy': [0, 0, 1900, 1000]},
                                                {'id': 2, 'class': 'cup', 'conf': .8, 'xyxy': [50, 50, 200, 200]}]} for r in rows]
    fixations = [{'id': 1, 'start': times[0], 'end': times[-1], 'blink_like': False}]
    hits = sample_objects(rows, times, detections)
    assert hits == [(2, 'cup')] * 5                                 # the cup, not the person that also holds it
    assert covered_samples(times, detections) == [True] * 5
    associate_objects(fixations, times, hits, covered_samples(times, detections))
    assert fixations[0]['object_id'] == 2 and fixations[0]['object_class'] == 'cup' and fixations[0]['object_result'] == 'on'
    fixations[0]['start'] = 1.5; del fixations[0]['object_id']
    assert sample_objects(rows, [1.6], detections) == [None]        # the detections are 0.6 s away: too far
    associate_objects(fixations, [1.6], [None], [False])
    assert 'object_id' not in fixations[0] and fixations[0]['object_result'] == 'no_detection'


def test_a_fixation_is_on_an_object_only_when_most_of_its_samples_are_in_its_box():
    """Until 2026-12-16 one sample inside any box was enough, and samples from outside the fixation were counted."""
    box = [{'id': 7, 'class': 'cup', 'conf': .8, 'xyxy': [200, 200, 400, 400]}]
    few = stare(.8, 100, 100) + stare(.1, 300, 300, start=.8)                 # 96 samples off the cup, then 12 on it
    most = stare(.1, 100, 100) + stare(.8, 300, 300, start=.1)                # 12 off it, then 96 on it
    for rows, expected in ((few, 'few_hits'), (most, 'on')):
        times = [r['t'] for r in rows]
        detections = [{'t': r['t'], 'boxes': box} for r in rows]
        fixation = [{'id': 1, 'start': times[0], 'end': times[-1], 'blink_like': False}]
        associate_objects(fixation, times, sample_objects(rows, times, detections), covered_samples(times, detections))
        assert fixation[0]['object_result'] == expected and fixation[0]['object_samples'] == 108 and fixation[0]['object_covered'] == 1.
        assert fixation[0].get('object_id') == (7 if expected == 'on' else None)
    # a short fixation with two samples on the cup: too few to say
    rows = stare(.02, 300, 300); times = [r['t'] for r in rows]
    assert len(rows) == OBJECT_MIN_SAMPLES - 1
    detections = [{'t': r['t'], 'boxes': box} for r in rows]
    fixation = [{'id': 1, 'start': times[0], 'end': times[-1], 'blink_like': False}]
    associate_objects(fixation, times, sample_objects(rows, times, detections), covered_samples(times, detections))
    assert fixation[0]['object_result'] == 'few_hits'
    # the gaze is on the cup, but the detector only looked at the start: not "looked at nothing"
    rows = stare(.5, 300, 300); times = [r['t'] for r in rows]
    detections = [{'t': 0., 'boxes': box}]
    fixation = [{'id': 1, 'start': times[0], 'end': times[-1], 'blink_like': False}]
    hits = sample_objects(rows, times, detections)
    associate_objects(fixation, times, hits, covered_samples(times, detections))
    assert fixation[0]['object_result'] == 'no_detection' and fixation[0]['object_covered'] < .2 and fixation[0]['object_hits'] < 10
    # on the cup, nothing else in the box: it is in no box
    rows = stare(.5, 300, 300); times = [r['t'] for r in rows]
    detections = [{'t': r['t'], 'boxes': [{'id': 9, 'class': 'book', 'conf': .8, 'xyxy': [800, 800, 1000, 1000]}]} for r in rows]
    fixation = [{'id': 1, 'start': times[0], 'end': times[-1], 'blink_like': False}]
    associate_objects(fixation, times, sample_objects(rows, times, detections), covered_samples(times, detections))
    assert fixation[0]['object_result'] == 'not_in_a_box'


def test_revisits_are_comings_back_not_the_next_fixation_on_the_same_object():
    """Until 2026-12-16 every later fixation on an object counted as a revisit."""
    fixations = [{'id': k + 1, 'start': k, 'end': k + .5, 'blink_like': False} for k in range(6)]
    for f, object_id in zip(fixations, [1, 1, 2, 1, None, 1]):              # cup, cup, book, cup, nothing, cup
        if object_id is not None: f['object_id'], f['object_class'] = object_id, 'cup' if object_id == 1 else 'book'
    detections = [{'t': 0., 'boxes': [{'id': 1, 'class': 'cup', 'conf': .8, 'xyxy': [0, 0, 10, 10], 'votes': {'cup': 5, 'bowl': 1}},
                                      {'id': 2, 'class': 'book', 'conf': .8, 'xyxy': [20, 20, 30, 30]}]}]
    rows, classes, transitions = object_tables(fixations, detections, (1920, 1080))
    assert {r['id']: (r['fixations'], r['revisits']) for r in rows} == {1: (4, 2), 2: (1, 0)}
    assert [(t['from'], t['to']) for t in transitions] == [(1, 2), (2, 1)]      # looking at nothing in between is no transition
    votes = {r['id']: r['class_votes'] for r in rows}
    assert votes[1] == 'cup 5, bowl 1' and votes[2] == ''                       # how often the detector renamed the object


def test_a_failed_detection_has_no_pupil_size():
    """eye/samples.csv keeps zeros, or an ellipse too odd to use, where no pupil was detected: that is no very
    small pupil. (Until 2026-12-14 those zeros went into the pupil statistics.)"""
    assert pupil_size({'status_2d': 'valid', 'ellipse_axis0_px': '30.5', 'ellipse_axis1_px': '34'}) == 34
    assert pupil_size({'status_2d': 'implausible_axes', 'ellipse_axis0_px': '0.0', 'ellipse_axis1_px': '0.0'}) is None
    assert pupil_size({'status_2d': 'low_confidence', 'ellipse_axis0_px': '30.0', 'ellipse_axis1_px': '31.0'}) is None
    assert pupil_size({'status_2d': 'valid', 'ellipse_axis0_px': '', 'ellipse_axis1_px': ''}) is None


def test_every_sample_is_placed_in_its_fixation_its_saccade_its_gap_and_its_pupil_less_stretch():
    rows, times = build(PLAN)
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {})
    fixation_id, saccade_id, loss_id, gap_id = sample_events(fixations, saccades, stretches, times, gaps)
    assert len(fixation_id) == len(saccade_id) == len(loss_id) == len(gap_id) == len(rows)
    assert sum(1 for value in fixation_id if value) == sum(f['n'] for f in fixations)          # every fixation takes its own samples
    assert sorted({value for value in saccade_id if value}) == [s['id'] for s in saccades]
    assert sorted({value for value in loss_id if value}) == list(range(1, len(stretches) + 1))
    assert sorted({value for value in gap_id if value}) == [g['id'] for g in gaps]
    for saccade in saccades:                                      # the rows after the last sample of one fixation, up to the first sample of the next
        inside = [k for k, value in enumerate(saccade_id) if value == saccade['id']]
        before = [k for k, value in enumerate(fixation_id) if value == saccade['from']]
        after = [k for k, value in enumerate(fixation_id) if value == saccade['to']]
        assert inside[0] == before[-1] + 1 and inside[-1] == after[0] and len(inside) == inside[-1] - inside[0] + 1
    for gap in gaps:                                              # a gap stops short of the sample the next fixation starts with
        inside = [k for k, value in enumerate(gap_id) if value == gap['id']]
        after = [k for k, value in enumerate(fixation_id) if value == gap['to']]
        assert inside and inside[-1] == after[0] - 1 and fixation_id[inside[0]] is None and fixation_id[inside[-1]] is None
    assert all(not rows[k]['pupil_ok'] for k, value in enumerate(loss_id) if value)              # a stretch holds only frames without a pupil
    # every frame between two fixations is in a saccade or in a gap, never in both
    between = [k for k, value in enumerate(fixation_id) if value is None and rows[k]['gaze_ok']]
    assert all(bool(saccade_id[k]) != bool(gap_id[k]) for k in between)


def test_every_file_names_each_frame_the_same_way():
    """Until 2026-12-16 the CSV named only saccades and fixations, the workbook also blinks and losses."""
    rows, times = build(PLAN[:7] + [('out', .3)] + PLAN[7:])           # the plan, with a stretch out of the picture in the middle
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920, 1080), dict(PARAMS), {})
    labels = sample_labels(rows, times, fixations, saccades, gaps, stretches)
    names = Counter(label[0] for label in labels)
    assert names['blink'] > 10 and names['gap'] > 10 and names['fixation'] > 300 and names['saccade'] > 10
    for (event, fixation, saccade, loss, gap), row in zip(labels, rows):
        if event in ('blink', 'loss', 'no_eyes'): assert not row['gaze_ok'] and loss     # a frame without a gaze point goes by its stretch
        if event == 'gap': assert gap and not fixation and not saccade and not loss         # a frame of a gap that no stretch names
        if event == 'saccade': assert saccade and row['gaze_ok']
        if event == 'fixation': assert fixation and row['gaze_ok']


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
    rows, times = build([('fix', .6, 500, 400), ('sac', .1, 500, 400, 800, 400), ('fix', .6, 800, 400), ('blink', .08), ('fix', .4, 800, 400),
                         ('out', .2), ('fix', .3, 800, 400)])
    output = tmp_path / 'metrics'
    params = dict(PARAMS)
    calibration = {'method_zh': '卡片标定', 'fit_points': 8, 'in_sample': 4., 'cross_validated': 9., 'held_out': 11.}
    summary, fixations, saccades, gaps, stretches, windows, objects = metrics.core(rows, times, (1920., 1080.), params, calibration)
    text = metrics.write_tables(output, summary, fixations, saccades, gaps, stretches, windows, rows, times, None)
    (output / '眼动指标报告.md').write_text(text, encoding='utf8')
    assert (output / 'fixations.csv').read_text(encoding='utf-8-sig').startswith('id,start_s')
    assert (output / 'saccades.csv').is_file() and (output / 'blinks.csv').is_file() and (output / 'gaps.csv').is_file()
    events = (output / 'gaze_events.csv').read_text(encoding='utf-8-sig').splitlines()
    assert events[0].endswith('event,fixation_id,saccade_id,loss_id,gap_id,object_id,object_class') and len(events) == len(rows) + 1
    named = Counter(line.split(',')[-7] for line in events[1:])
    assert named['blink'] > 5 and named['gap'] > 10 and named['fixation'] > 100            # the same names as the workbook uses
    assert (output / 'windows.csv').is_file() and (output / 'metrics_overview.csv').is_file()
    saved = json.loads((output / 'summary.json').read_text(encoding='utf8'))
    assert saved['calibration']['fit_points'] == 8 and saved['param_zh']['radius_px'] and saved['gaps']['count'] == 2
    assert '## 注视' in text and '阈值' in text and '不算扫视' in text


def test_a_segment_without_one_valid_gaze_point_still_gets_its_report_and_tables(tmp_path):
    """Until 2026-12-16 the report stopped with a TypeError on the empty 标定范围内占比, and the dashboard and
    the workbook were never written."""
    from eyetrack import metrics
    for number, plan in enumerate(([('blink', .5), ('out', 1.0), ('blink', .5)], [('fix', .05, 500, 400), ('blink', 1.)], [('blink', .02)])):
        rows, times = build(plan)
        summary, fixations, saccades, gaps, stretches, windows, objects = metrics.core(rows, times, (1920, 1080), dict(PARAMS), {})
        assert summary['fixations']['count'] == 0 and summary['saccades']['count'] == 0 and summary['gaps']['count'] == 0
        assert summary['saccades']['efficiency'] is None and summary['blinks']['per_minute'] is not None
        text = metrics.write_tables(tmp_path / f'plan{number}', summary, fixations, saccades, gaps, stretches, windows, rows, times, None)
        shown = '—' if summary['quality']['support_share'] is None else '100%'
        assert '没有识别出注视' in text and f'| 标定范围内占比 | {shown} |' in text and '| 扫视 | — |' not in text
    rows, times = build([('blink', .5), ('out', 1.0), ('blink', .5)])
    summary, *_ = metrics.core(rows, times, (1920, 1080), dict(PARAMS), {})
    assert summary['quality']['gaze_valid_rate'] == 0. and summary['quality']['support_share'] is None
