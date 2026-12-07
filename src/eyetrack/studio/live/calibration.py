"""Live screen calibration: the page shows the targets, the console reports each one as it appears, and the eye
stream and the scene picture of the next fraction of a second give one calibration point per target."""
from __future__ import annotations
import json
import threading
import time
from pathlib import Path

import numpy as np

from ...apply_calibration import support_hull
from ...calibration import accuracy_markdown, accuracy_summary, fit_and_evaluate, plot_evaluation, robust_keep
from ...cli import dump_json
from .jpeg import host_time_us

WINDOW_S = (.45, .30)      # seconds: from this long after a target is shown until this long before it goes
MIN_EYE, MIN_SCENE = 30, 3  # pupil samples and scene frames with the target that a window must hold
SCOPE = 'this wearer, this wearing session, at the distance of the screen used to calibrate; not physical 3D gaze'
METHOD = 'live screen calibration; targets drawn by the console page, which reports when each one appears'
SUGGEST_PX = 40.            # held-out median above this: suggest calibrating again (a rule of thumb, not validated)


class CalibrationError(ValueError):
    """The calibration cannot be used; the message is shown to the user as it is."""


def window_us(slide, shown_at_us, window_s):
    """Where a target's window lies, in host microseconds: from ``window_s[0]`` seconds after the target was shown
    until ``window_s[1]`` seconds before it goes."""
    lo = int(shown_at_us + window_s[0] * 1e6)
    return lo, max(lo, int(shown_at_us + (slide['duration_s'] - window_s[1]) * 1e6))


def windows(schedule, shown, window_s=WINDOW_S):
    """The windows of every target the page reported."""
    start_of = {}
    for event in shown: start_of.setdefault(event['target_id'], event['at_us'])
    return [window_us(s, start_of[s['target_id']], window_s) for s in schedule['slides'] if s['target_id'] in start_of]


def load_schedule(path):
    schedule = json.loads(Path(path).read_text(encoding='utf8'))
    schedule['by_id'] = {s['target_id']: s for s in schedule['slides']}
    return schedule


def saved_calibrations(output_root):
    """Every live calibration on disk, newest first, with the figure that matters."""
    out = []
    for mapping in sorted(Path(output_root).glob('live-*/mapping.json'), reverse=True):
        try:
            model = json.loads(mapping.read_text(encoding='utf8'))
            path = mapping.parent / 'accuracy_zh.json'; summary = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
        except (OSError, ValueError):
            continue
        held = (summary.get('held_out') or {})
        out.append({'folder': mapping.parent.name, 'created': time.strftime('%Y-%m-%d %H:%M', time.localtime(mapping.stat().st_mtime)),
                    'fit_points': len(model.get('fit_target_ids', [])), 'model_kind': model.get('kind'),
                    'held_out_median': held.get('median_px'), 'cross_median': (summary.get('cross_validated') or {}).get('median_px'),
                    'in_sample_median': (summary.get('in_sample') or {}).get('median_px'), 'output_scale': model.get('output_scale')})
    return out


def load_mapping(mapping_path):
    """A saved mapping with the support its correspondences define; returns (model, hull, summary or None)."""
    path = Path(mapping_path); model = json.loads(path.read_text(encoding='utf8'))
    folder = path.parent
    correspondence = json.loads((folder / 'correspondences.json').read_text(encoding='utf8')) if (folder / 'correspondences.json').exists() else None
    if correspondence is None: raise CalibrationError('mapping.json 旁边没有 correspondences.json，无法确定标定范围。')
    hull = support_hull(model, correspondence)
    summary = None
    if (folder / 'accuracy_zh.json').exists(): summary = json.loads((folder / 'accuracy_zh.json').read_text(encoding='utf8'))
    return model, hull, summary


def collect(schedule, shown, tracker, watcher, scene_size, window_s=WINDOW_S, min_eye=MIN_EYE, min_scene=MIN_SCENE):
    """One row per target from what the eye stream and the scene picture held in each target's window."""
    start_of = {}
    for event in shown: start_of.setdefault(event['target_id'], event['at_us'])
    correspondence, window_rows = [], []
    for index, slide in enumerate(schedule['slides']):
        if slide['role'] == 'prepare_not_fit': continue
        row = {'segment': len(correspondence), 'slide': slide['slide'], 'phase': slide['phase'], 'role': slide['role'], 'target_id': slide['target_id'],
               'expected_norm': [slide['x_norm'], slide['y_norm']], 'shown_at_us': start_of.get(slide['target_id']),
               'usable': False, 'unusable_reason': '', 'stability_warning': False}
        correspondence.append(row)
        if row['shown_at_us'] is None:
            row['unusable_reason'] = '页面没有上报这个目标'; continue
        lo, hi = window_us(slide, row['shown_at_us'], window_s)
        row.update(window_start_us=lo, window_end_us=hi, window_rule=f'from {window_s[0]:g} s after the target was shown until {window_s[1]:g} s before it goes')
        eye = tracker.samples_between(lo, hi); valid = [r for r in eye if r['status_2d'] == 'valid' and r.get('pupil_x_px') is not None]
        looks = [r for r in watcher.results_between(lo, hi) if r['target_valid']]
        row.update(total_window_frames=len(eye), valid_frames=len(valid), scene_target_frames=len(looks))
        if not valid: row['unusable_reason'] = f'窗口内没有有效的瞳孔样本（{len(eye)} 帧）'; continue
        points = np.array([[float(r['pupil_x_px']), float(r['pupil_y_px'])] for r in valid])
        keep = robust_keep(points); selected = [r for r, k in zip(valid, keep) if k]
        spread = float(np.linalg.norm(np.percentile(points[keep], 95, axis=0) - np.percentile(points[keep], 5, axis=0)))
        row.update(eye_median=np.median(points[keep], axis=0).tolist(), eye_p05=np.percentile(points[keep], 5, axis=0).tolist(),
                   eye_p95=np.percentile(points[keep], 95, axis=0).tolist(), eye_spread_p05_p95_px=spread, kept_frames=len(selected),
                   stability_warning=spread > 5, target_scene_median=np.median([r['target_scene'] for r in looks], axis=0).tolist() if looks else None,
                   nominal_scene_median=np.median([r['nominal_scene'] for r in looks], axis=0).tolist() if looks and looks[0].get('nominal_scene') else None,
                   scene_markers=[min(r['markers'] for r in looks), max(r['target_score'] for r in looks)] if looks else None)
        reasons = []
        if len(selected) < min_eye: reasons.append(f'稳定的瞳孔样本只有 {len(selected)} 个，少于 {min_eye}')
        if len(looks) < min_scene: reasons.append(f'场景画面里检出目标的帧只有 {len(looks)} 帧，少于 {min_scene}')
        row['unusable_reason'] = '；'.join(reasons); row['usable'] = not reasons
        if not row['usable']: continue                          # only usable targets take part in the fit and the scoring
        for r in selected:
            window_rows.append({'eye_frame': int(r['frame']), 'target_id': row['target_id'], 'role': row['role'], 'segment': row['segment'],
                                'eye_x': float(r['pupil_x_px']), 'eye_y': float(r['pupil_y_px']), 'host_batch_us': int(r['host_batch_us']),
                                'target_x': row['target_scene_median'][0], 'target_y': row['target_scene_median'][1]})
    return correspondence, window_rows


class LiveCalibration:
    """One run, from the first target to the saved mapping. The page is trusted for when a target appeared;
    if it stops reporting, the run is given up (see :meth:`watchdog`).

    The eye samples of a window are every eye frame that arrived in it, whether the live thread looked at it as it
    came or only now that the run is over (see :meth:`Tracker.fill`)."""

    def __init__(self, schedule, tracker, watcher, output_root, recordings_root=None, window_s=WINDOW_S, min_eye=MIN_EYE, min_scene=MIN_SCENE):
        self.schedule, self.tracker, self.watcher = schedule, tracker, watcher
        self.window_s, self.min_eye, self.min_scene = window_s, min_eye, min_scene
        self.output_root, self.recordings_root = Path(output_root), recordings_root
        self.state = 'idle'; self.token = None; self.started_us = None; self.shown = []; self.result = None; self.message = None
        self.folder = None; self.model = None; self.duration = float(schedule['duration_s']); self.lock = threading.RLock(); self.afterwards = 0

    def begin(self):
        self.token = f'{time.time_ns() >> 10:x}'; self.state = 'running'; self.started_us = host_time_us(); self.shown = []
        self.result = None; self.message = None; self.folder = None; self.model = None; self.afterwards = 0
        self.watcher.results.clear(); self.watcher.set_expect((.5, .5)); self.watcher.set_want(True)
        self.tracker.hold(True)
        return self.token

    def target_shown(self, target_id):
        slide = self.schedule['by_id'].get(target_id)
        if self.state != 'running' or slide is None: return
        self.shown.append({'target_id': target_id, 'at_us': host_time_us(), 'x_norm': slide['x_norm'], 'y_norm': slide['y_norm'], 'role': slide['role']})
        self.watcher.set_expect((slide['x_norm'], slide['y_norm']))

    def watchdog(self, scene_size=None):
        """Give the run up when the page has gone quiet; finish it by itself when every target has been shown
        and the last window is over, in case the page's final message never arrives."""
        if self.state != 'running': return
        now = host_time_us(); elapsed = (now - self.started_us) / 1e6
        quiet = (now - self.shown[-1]['at_us']) / 1e6 if self.shown else elapsed
        if quiet > self.duration / len(self.schedule['slides']) + 2.5 or elapsed > self.duration + 8:
            self.fail('显示页面没有响应：窗口可能被最小化或切到了后台')
        elif len(self.shown) >= len(self.schedule['slides']) and quiet > self.schedule['slides'][-1]['duration_s'] - self.window_s[1] + .6:
            self.finish(scene_size)

    def progress(self):
        """What the console shows while the targets run: how many of the targets (the prepare slide not counted) have appeared."""
        if self.state != 'running': return None
        elapsed = (host_time_us() - self.started_us) / 1e6
        targets = [s for s in self.schedule['slides'] if s['role'] != 'prepare_not_fit']
        return {'shown': sum(1 for e in self.shown if e['role'] != 'prepare_not_fit'), 'total': len(targets),
                'current': self.shown[-1]['target_id'] if self.shown else '准备', 'elapsed_s': round(elapsed, 1), 'total_s': self.duration}

    def finish(self, scene_size):
        """The page has shown every target: pair, fit, score, save, and hand the mapping to the tracker.
        From here on the run can no longer be cancelled or given up: the state says ``finishing`` while it computes."""
        with self.lock:
            if self.state != 'running': return None
            self.state = 'finishing'
            try:
                scale = np.array([float(scene_size[0]), float(scene_size[1])]) if scene_size else np.array([1920., 1080.])
                self.afterwards = self.tracker.fill(windows(self.schedule, self.shown, self.window_s))   # what the live thread passed over
                correspondence, window_rows = collect(self.schedule, self.shown, self.tracker, self.watcher, scene_size, self.window_s, self.min_eye, self.min_scene)
                bad = [r for r in correspondence if r['role'] == 'fit' and not r['usable']]
                if bad:
                    raise CalibrationError('有标定目标没有取到足够的数据：' + '、'.join(f"{r['target_id']}（{r['unusable_reason']}）" for r in bad) +
                                           '。请让佩戴者看着每个目标的中心，并确认显示器完整出现在场景画面里。')
                stable = [r for r in correspondence if r['role'] == 'fit' and not r['stability_warning']]
                if len(stable) < 6: raise CalibrationError(f'稳定的标定点只有 {len(stable)} 个，少于 6 个。请摘下眼镜重新戴好，正对显示器坐稳后再试一次。')
                model, selection, candidates, evaluations = fit_and_evaluate(correspondence, window_rows, scale, SCOPE)
            except CalibrationError as error:
                self.fail(str(error)); return None
            except Exception as error:                              # the run must not stay unfinished, whatever went wrong
                self.fail(f'计算标定结果时出错（{type(error).__name__}: {error}）。请再标定一次；还出错的话把这个提示告诉我。'); return None
            self.folder = self._new_folder(); model['calibration_method'] = METHOD
            summary = accuracy_summary(correspondence, evaluations, model)
            summary['source'] = f'现场屏幕标定 {self.folder.name}，场景画面 {int(scale[0])}×{int(scale[1])}'
            summary['suggestion'] = self._suggestion(summary)
            summary['eye_frames'] = {r['target_id']: [r.get('total_window_frames', 0), r.get('kept_frames') or 0] for r in correspondence}   # in the window, and stable
            self._save(self.folder, model, selection, candidates, evaluations, correspondence, summary, scene_size)
            self.model = model; self.result = summary; self.state = 'done'; self.message = None
        self.tracker.set_mapping(model, support_hull(model, correspondence))
        self.watcher.set_want(False)
        return summary

    def _suggestion(self, summary):
        held = (summary.get('held_out') or {}).get('median_px')
        if held is None: return '这次没有可用的独立检验点，无法给出建议。'
        if held <= SUGGEST_PX: return '可以开始实时预览。'
        return f'建议重新标定：独立检验点的偏差偏大（中位数 {held:.0f} 像素，超过约 {SUGGEST_PX}）。摘下眼镜重新戴好，正对显示器坐稳后再试一次。'

    def _new_folder(self):
        base = f'live-{time.strftime("%Y%m%d-%H%M%S")}'
        for n in range(50):                                     # two calibrations within one second
            folder = self.output_root / (base if n == 0 else f'{base}-{n}')
            if not folder.exists(): return folder
        raise OSError('无法为标定结果新建目录')

    def _save(self, folder, model, selection, candidates, evaluations, correspondence, summary, scene_size):
        folder.mkdir(parents=True, exist_ok=False)
        model = dict(model); model['created'] = time.strftime('%Y-%m-%d %H:%M:%S')
        dump_json(folder / 'mapping.json', model); dump_json(folder / 'model_selection.json', selection)
        dump_json(folder / 'candidate_models.json', candidates); dump_json(folder / 'correspondences.json', correspondence)
        dump_json(folder / 'target_evaluation.json', evaluations); dump_json(folder / 'accuracy_zh.json', summary)
        report = {'method': METHOD, 'created': model['created'], 'scene_size': list(scene_size or []), 'fit_points': summary['fit_points'],
                  'model_kind': model['kind'], 'fit_target_center_errors': dict(summary['in_sample'], in_sample=True),
                  'independent_unseen_target_center_errors': summary['held_out'], 'cross_validated_center_errors': summary['cross_validated'],
                  'validation_not_used_for_fitting_or_model_choice': True, 'timing': 'targets drawn by the page and reported by it; eye samples by host reception time',
                  'windows_s': list(self.window_s), 'window_rule': 'from windows_s[0] s after the target was shown until windows_s[1] s before it goes',
                  'eye_frames': {'in_windows': sum(r.get('total_window_frames', 0) for r in correspondence), 'looked_at_after_the_run': self.afterwards,
                                 'note': 'every eye frame that arrived in a window is used; those the live thread passed over were looked at once the run was over'},
                  'minimum_samples': {'eye': self.min_eye, 'scene_frames': self.min_scene},
                  'units': f"native {int(model['output_scale'][0])}x{int(model['output_scale'][1])} scene pixels; no degree conversion",
                  'targets': [{k: r.get(k) for k in ('target_id', 'role', 'usable', 'unusable_reason', 'shown_at_us', 'kept_frames', 'scene_target_frames')} for r in correspondence]}
        dump_json(folder / 'report.json', report); plot_evaluation(evaluations, folder, tuple(model['output_scale']))
        (folder / '准确度报告.md').write_text(accuracy_markdown(summary, f'现场屏幕标定 {model["created"]}', tuple(model['output_scale'])), encoding='utf8')
        # The same list as a slide manifest, so the recording of this session can be processed again later.
        manifest = {k: v for k, v in self.schedule.items() if k != 'by_id'}
        manifest['slides'] = [dict(s, shown_at_us=next((e['at_us'] for e in self.shown if e['target_id'] == s['target_id']), None)) for s in self.schedule['slides']]
        dump_json(folder / 'live_calibration.json', manifest)
        return folder

    def adopt(self, summary, model):
        """A saved mapping is used instead of a new calibration; it is shown as the current result."""
        self.state = 'done'; self.result = summary; self.model = model; self.message = None; self.token = None; self.shown = []
        self.watcher.set_want(False); self.tracker.hold(False)

    def fail(self, message):
        """End the run with a message; False when there was no run to end (or it was already over)."""
        with self.lock:
            if self.state not in ('running', 'finishing'): return False
            self.state = 'failed'; self.message = message; self.watcher.set_want(False); self.tracker.hold(False)
        return True

    def cancel(self, reason=''):
        """End a running run without a result (the page was closed, Esc was pressed); False when there was nothing to end."""
        with self.lock:
            if self.state != 'running': return False
            self.state = 'idle'; self.message = None; self.watcher.set_want(False); self.tracker.hold(False)
        return True

    def snapshot(self):
        return {'state': self.state, 'progress': self.progress(), 'result': self.result, 'message': self.message,
                'folder': self.folder.name if self.folder else None}
