import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from eyetrack.apply_calibration import map_sample, support_hull
from eyetrack.calibration import fit_and_evaluate
from eyetrack.mapping import fit_model, leave_one_out, predict
from eyetrack.studio.live import calibration as live

ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = ROOT / 'src' / 'eyetrack' / 'studio' / 'schedule.json'


def squeezed(hold=.5, gap=.05, prepare=.3):
    """The real order and positions, squeezed in time so a test need not wait 47 s."""
    schedule = live.load_schedule(SCHEDULE)
    for slide in schedule['slides']:
        first = slide['role'] == 'prepare_not_fit'
        slide['duration_s'] = prepare if first else hold; slide['gap_s'] = 0. if first else gap
    schedule['duration_s'] = sum(s['duration_s'] + s['gap_s'] for s in schedule['slides'])
    return schedule


SQUEEZED_WINDOW = (.22, .45)      # from 0.22 s to 0.45 s of a 0.5 s target: the eye has arrived, the next target is not up yet


class Streams:
    """Eye samples and scene looks made from a known plan, without any thread or image."""

    def __init__(self, forward, eye_per_target=60, looks_per_target=6, no_looks=()):
        self.forward, self.eye_per_target, self.looks_per_target, self.no_looks = forward, eye_per_target, looks_per_target, set(no_looks)
        self.rows, self.looks = [], []

    def show(self, schedule, shown):
        for slide in schedule['slides']:
            if slide['role'] == 'prepare_not_fit' or slide['target_id'] not in shown: continue
            scene = np.array([slide['x_norm'] * 960, slide['y_norm'] * 540]); eye = self.forward(scene); at = shown[slide['target_id']]
            count = self.eye_per_target; opened = (live.WINDOW_S[0] + .02) * 1e6      # from the moment the sample window opens
            for k in range(count):
                jitter = np.random.default_rng(k).normal(0, .3, 2)
                self.rows.append({'frame': len(self.rows) + 1, 'host_batch_us': int(at + opened + k / 120 * 1e6), 'status_2d': 'valid',
                                  'pupil_x_px': float(eye[0] + jitter[0]), 'pupil_y_px': float(eye[1] + jitter[1])})
            for k in range(0 if slide['target_id'] in self.no_looks else self.looks_per_target):
                self.looks.append({'t_us': int(at + opened + k * .1e6), 'target_valid': True, 'markers': 4, 'target_score': .9,
                                   'target_scene': [float(scene[0] + k * .1), float(scene[1])], 'nominal_scene': scene.tolist()})

    def samples_between(self, start, end):
        return [r for r in self.rows if start <= r['host_batch_us'] <= end]

    def results_between(self, start, end):
        return [r for r in self.looks if start <= r['t_us'] <= end]


def test_points_are_paired_fitted_and_scored_from_known_samples():
    schedule = live.load_schedule(SCHEDULE); shown = {}
    start = 1_800_000_000_000_000; t = start
    for slide in schedule['slides']:
        shown[slide['target_id']] = t; t += int((slide['duration_s'] + slide['gap_s']) * 1e6)
    forward = lambda scene: np.array([.09, .02]) * scene[0] + np.array([.02, -.11]) * scene[1] + np.array([40., 180.])
    streams = Streams(forward); streams.show(schedule, shown)
    # samples later in a target's dwell count too, but not the last stretch, where the eye may set off early
    late = forward(np.array([.5 * 960, .5 * 540]))
    streams.rows += [{'frame': 9001, 'host_batch_us': int(shown['C5'] + 2.6e6), 'status_2d': 'valid', 'pupil_x_px': float(late[0]), 'pupil_y_px': float(late[1])},
                     {'frame': 9002, 'host_batch_us': int(shown['C5'] + 2.85e6), 'status_2d': 'valid', 'pupil_x_px': 1., 'pupil_y_px': 1.}]
    correspondence, window_rows = live.collect(schedule, [{'target_id': k, 'at_us': v} for k, v in shown.items()], streams, streams, [960, 540])
    assert len(correspondence) == 13 and all(r['usable'] for r in correspondence)
    assert all(r['window_end_us'] - r['window_start_us'] == 2_200_000 for r in correspondence)       # 3 s shown: from 0.60 s to 2.80 s
    assert correspondence[0]['total_window_frames'] == 61 and correspondence[0]['kept_frames'] == 61
    assert [r['segment'] for r in correspondence] == list(range(13)) and len(window_rows) == 13 * 60 + 1
    scale = np.array([960., 540.])
    model, selection, candidates, evaluations = fit_and_evaluate(correspondence, window_rows, scale, live.SCOPE)
    assert model['output_scale'] == [960.0, 540.0] and len(model['fit_target_ids']) == 9
    for r in correspondence:                                       # the true plan is affine: every target is recovered
        point = predict(model, [r['eye_median']])[0] * scale
        assert np.linalg.norm(point - np.array(r['target_scene_median'])) < 2.
    summary = live.accuracy_summary(correspondence, evaluations, model)
    assert summary['held_out']['samples'] == 4 and summary['held_out']['median_px'] < 2 and summary['fit_points'] == 9


def test_targets_without_enough_data_are_named_and_stop_the_fit():
    schedule = live.load_schedule(SCHEDULE); shown = {}
    start = 1_800_000_000_000_000; t = start
    for slide in schedule['slides']:
        shown[slide['target_id']] = t; t += int((slide['duration_s'] + slide['gap_s']) * 1e6)
    forward = lambda scene: np.array([.09, .02]) * scene[0] + np.array([.02, -.11]) * scene[1] + np.array([40., 180.])
    streams = Streams(forward, eye_per_target=5, no_looks=('C7',)); streams.show(schedule, shown)       # C7: the screen was not in view
    correspondence, window_rows = live.collect(schedule, [{'target_id': k, 'at_us': v} for k, v in shown.items()], streams, streams, [960, 540])
    by = {r['target_id']: r for r in correspondence}
    assert not by['C3']['usable'] and '5' in by['C3']['unusable_reason'] and '30' in by['C3']['unusable_reason']
    assert not by['C7']['usable'] and '场景画面' in by['C7']['unusable_reason'] and by['C7']['target_scene_median'] is None
    missing = live.collect(schedule, [], streams, streams, [960, 540])[0]
    assert all(r['unusable_reason'] == '页面没有上报这个目标' for r in missing)


def test_leave_one_out_matches_a_direct_refit():
    rng = np.random.default_rng(5); x = rng.normal(0, 30, (9, 2)); y = x * [.5, -.7] + [3, 4]
    model = fit_model(x, y, 'affine', 0.)
    results = leave_one_out(model, x, y)
    assert len(results) == 9 and all('model' in r for r in results)
    for i, r in enumerate(results):
        keep = [j for j in range(9) if j != i]
        direct = fit_model(x[keep], y[keep], 'affine', 0.)
        assert np.allclose(predict(r['model'], [x[i]]), predict(direct, [x[i]]))
    few = leave_one_out(fit_model(x[:6], y[:6], 'quadratic', .01), x[:3], y[:3])
    assert all('error' in r for r in few)                          # a quadratic model cannot be refitted on two points


def detector_settings():
    return json.loads((ROOT / 'configs' / 'eye_experiment.json').read_text(encoding='utf8'))['detector_2d']


def eye_picture():
    """One eye picture with the pupil in the middle, as the synthetic camera draws it."""
    from eyetrack.studio.live.synthetic import SyntheticSource
    picture = SyntheticSource()._eye_image(np.array([160., 120.]), False)
    return cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def test_frames_the_live_thread_passes_over_are_looked_at_once_the_run_is_over():
    from eyetrack.studio.live.hub import Frame, Hub
    from eyetrack.studio.live.tracker import Tracker
    frames = Hub(4); tracker = Tracker(frames, detector_settings()); tracker.start()
    try:
        tracker.hold(True)                                         # a calibration has begun
        picture = eye_picture(); start = 1_800_000_000_000_000
        for first in range(1, 201, 10):                            # ten frames at a time, then a pause: more than the thread can look at as they come
            for seq in range(first, first + 10): frames.publish(Frame(picture, start + seq * 8333, seq))
            time.sleep(.05)
        time.sleep(.3)
        window = [(start, start + 10 ** 9)]; live_frames = {r['frame'] for r in tracker.samples_between(*window[0])}
        assert 0 < len(live_frames) < 200                          # it fell behind, as on a slow computer
        assert tracker.fill(window) == 200 - len(live_frames)
        every = tracker.samples_between(*window[0])
        assert [r['frame'] for r in every] == list(range(1, 201))  # every frame that came, in the order they came
        assert all(r['status_2d'] == 'valid' for r in every) and abs(every[0]['pupil_x_px'] - 160) < 2
        assert tracker.fill(window) == 0                           # nothing waits any more
    finally:
        tracker.stop()


def test_waiting_frames_give_up_the_oldest_beyond_their_count_and_their_size():
    from eyetrack.studio.live.hub import Frame
    from eyetrack.studio.live.tracker import Held
    held = Held(3, 10 ** 9)
    for seq in range(1, 6): held.append(Frame(b'x' * 400, seq, seq))
    assert [f.seq for f in held.frames] == [3, 4, 5]
    held = Held(100, 1000)
    for seq in range(1, 6): held.append(Frame(b'x' * 400, seq, seq))
    assert [f.seq for f in held.frames] == [4, 5] and held.size == 800
    assert [f.seq for f in held.take([(3, 4), (4, 5)])] == [4, 5] and not held.frames and held.size == 0


def test_many_waiting_frames_go_to_processes_and_give_the_same_rows(monkeypatch):
    from eyetrack.studio.live import tracker as module
    from eyetrack.studio.live.hub import Frame
    monkeypatch.setattr(module, 'POOL_OVER', 40); monkeypatch.setattr(module, 'worker_count', lambda most=8: 2)
    settings = detector_settings(); picture = eye_picture(); start = 1_800_000_000_000_000
    frames = [Frame(picture, start + seq * 8333, seq) for seq in range(1, 61)]
    assert len(module.detect(settings, frames)) == 60 and module.detect(settings, frames) == module.rows_of(settings, frames)


def test_whole_live_calibration_on_the_synthetic_wearer(tmp_path):
    from eyetrack.studio.live.capture import Capture
    from eyetrack.studio.live.synthetic import SyntheticSource
    schedule = squeezed(); capture = None
    try:
        capture = Capture(detector_settings()); synthetic = SyntheticSource()
        capture.start(synthetic.scene, synthetic.eye, synthetic=synthetic, source='synthetic')
        calibration = live.LiveCalibration(schedule, capture.tracker, capture.watcher, tmp_path / 'outputs', window_s=SQUEEZED_WINDOW, min_eye=8, min_scene=1)
        token = calibration.begin(); assert token
        began = time.perf_counter(); offset = 0.
        for slide in schedule['slides']:                            # the page: report every target as it is drawn
            while time.perf_counter() < began + offset: time.sleep(.005)
            calibration.target_shown(slide['target_id']); synthetic.look(slide['x_norm'], slide['y_norm'])
            offset += slide['duration_s'] + slide['gap_s']
        while calibration.progress()['elapsed_s'] < schedule['duration_s'] + .3: time.sleep(.02)
        summary = calibration.finish(capture.snapshot()['scene_size'])
        assert calibration.state == 'done', calibration.message
        assert summary['fit_points'] == 9 and summary['held_out']['samples'] == 4
        evaluation = json.loads((calibration.folder / 'target_evaluation.json').read_text(encoding='utf8'))
        wanted = {s['target_id']: s for s in schedule['slides']}
        errors = {e['target_id']: float(np.linalg.norm(np.array(e['predicted_center']) - np.array(synthetic.truth(wanted[e['target_id']]['x_norm'], wanted[e['target_id']]['y_norm']))))
                  for e in evaluation}
        assert np.median(list(errors.values())) < 12 and max(errors.values()) < 30, errors
        assert summary['in_sample']['median_px'] < 12
        for name in ('mapping.json', 'correspondences.json', 'candidate_models.json', 'model_selection.json', 'target_evaluation.json', 'report.json',
                     'accuracy_zh.json', '准确度报告.md', 'validation_plot.png', 'live_calibration.json'):
            assert (calibration.folder / name).is_file(), name
        saved = live.saved_calibrations(tmp_path / 'outputs')
        assert [s['folder'] for s in saved] == [calibration.folder.name] and saved[0]['held_out_median'] == summary['held_out']['median_px']
        model, hull, loaded = live.load_mapping(calibration.folder / 'mapping.json')
        assert hull.ndim == 2 and hull.shape[1] == 2 and 3 <= len(hull) <= 9 and loaded['fit_points'] == 9
        assert capture.tracker.mapping()['fit_target_ids'] == model['fit_target_ids']
        manifest = json.loads((calibration.folder / 'live_calibration.json').read_text(encoding='utf8'))
        assert [s['target_id'] for s in manifest['slides']] == [s['target_id'] for s in schedule['slides']] and all(s['shown_at_us'] for s in manifest['slides'])
        # how many eye frames each window held, and how many of them were looked at after the run
        counted = summary['eye_frames']
        assert set(counted) == {s['target_id'] for s in schedule['slides'] if s['role'] != 'prepare_not_fit'}
        assert all(8 <= stable <= came for came, stable in counted.values()) and sum(came for came, _ in counted.values()) > 13 * 15, counted   # fewer when the machine is busy
        report = json.loads((calibration.folder / 'report.json').read_text(encoding='utf8'))
        assert report['eye_frames']['in_windows'] == sum(came for came, _ in counted.values()) and report['eye_frames']['looked_at_after_the_run'] >= 0
        # The live mapping follows the eye to a place that was never calibrated.
        goal = (.4, .6); synthetic.look(*goal); time.sleep(.8)
        truth = synthetic.truth(*goal); samples = []
        while True:
            try: samples += capture.gaze.subscribe().get_nowait()
            except Exception: break
        point, status, _ = map_sample(model, {'status_2d': 'valid', 'pupil_x_px': float(synthetic.pupil[0]), 'pupil_y_px': float(synthetic.pupil[1])}, hull)
        assert status in ('mapped_in_support', 'extrapolated') and np.linalg.norm(point - np.array(truth)) < 30
        assert np.array_equal(support_hull(model, json.loads((calibration.folder / 'correspondences.json').read_text(encoding='utf8'))), hull)
        print()
        print('live synthetic calibration: in-sample', round(summary['in_sample']['median_px'], 1), 'cross', round(summary['cross_validated']['median_px'], 1),
              'held-out', round(summary['held_out']['median_px'], 1), '| error to the true plan, median', round(float(np.median(list(errors.values()))), 1),
              'max', round(max(errors.values()), 1), 'scene px')
    finally:
        if capture: capture.stop()


def test_a_page_that_stops_reporting_and_a_screen_out_of_view_both_fail(tmp_path):
    from eyetrack.studio.live.capture import Capture
    from eyetrack.studio.live.synthetic import SyntheticSource
    schedule = squeezed(); capture = None
    try:
        capture = Capture(detector_settings()); synthetic = SyntheticSource()
        capture.start(synthetic.scene, synthetic.eye, synthetic=synthetic, source='synthetic')
        calibration = live.LiveCalibration(schedule, capture.tracker, capture.watcher, tmp_path / 'outputs', window_s=SQUEEZED_WINDOW, min_eye=8, min_scene=1)
        calibration.begin(); time.sleep(.3)
        calibration.started_us -= 20_000_000; calibration.watchdog()
        assert calibration.state == 'failed' and '没有响应' in calibration.message
        calibration.begin()
        for slide in schedule['slides']: calibration.target_shown(slide['target_id'])     # nothing is ever shown on the screen
        assert calibration.finish([960, 540]) is None
        assert calibration.state == 'failed' and 'C5' in calibration.message and 'C9' in calibration.message and 'V1' not in calibration.message
        calibration.begin(); calibration.cancel(' Esc'); assert calibration.state == 'idle'
    finally:
        if capture: capture.stop()


def test_an_unexpected_error_while_finishing_ends_the_run_with_a_message(tmp_path, monkeypatch):
    from eyetrack.studio.live.capture import Capture
    from eyetrack.studio.live.synthetic import SyntheticSource
    schedule = squeezed(); capture = None

    def broken(*args, **kwargs): raise RuntimeError('boom')
    monkeypatch.setattr(live, 'collect', broken)
    try:
        capture = Capture(detector_settings()); synthetic = SyntheticSource()
        capture.start(synthetic.scene, synthetic.eye, synthetic=synthetic, source='synthetic')
        calibration = live.LiveCalibration(schedule, capture.tracker, capture.watcher, tmp_path / 'outputs', window_s=SQUEEZED_WINDOW, min_eye=8, min_scene=1)
        calibration.begin()
        for slide in schedule['slides']: calibration.target_shown(slide['target_id'])
        assert calibration.finish([960, 540]) is None
        assert calibration.state == 'failed' and '计算标定结果时出错（RuntimeError: boom）' in calibration.message
        assert calibration.snapshot()['progress'] is None and not (tmp_path / 'outputs').exists()
    finally:
        if capture: capture.stop()
