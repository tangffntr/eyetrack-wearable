"""Finding the screen and the calibration target in the scene picture, while a check or a calibration runs."""
from __future__ import annotations
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from ...scene_targets import SIZE, detect_scene

ANALYZE_HZ = 10.            # scene frames looked at per second; a full search costs about 100 ms, a hinted one 20 ms
TARGET_SCORE = .65          # the same threshold as the offline target recovery
KEEP_S = 90.


def analyze(data, near=None, t_us=None):
    """One scene frame: is the slide visible, are its corner marks found, where is the target.

    ``near`` (x, y in slide fractions) is where the target is expected when the program put it on the screen
    itself. ``fraction`` is how much of the scene image the screen's bounding box covers, width and height.
    """
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {'t_us': t_us, 'found': False, 'markers': 0, 'target_score': 0., 'target_valid': False, 'fraction': [0., 0.]}
    height, width = image.shape[:2]
    result, _ = detect_scene(image, near)
    if not result.get('screen_found'):
        return {'t_us': t_us, 'found': False, 'markers': 0, 'target_score': 0., 'target_valid': False, 'fraction': [0., 0.]}
    corners = np.asarray(result['corners'], float)
    fraction = [(corners[:, 0].max() - corners[:, 0].min()) / width, (corners[:, 1].max() - corners[:, 1].min()) / height]
    score = float(result['target_score']); markers = sum(1 for s in result['marker_scores'] if s >= .48)
    valid = bool(result['markers_found'] and score >= TARGET_SCORE)
    nominal = None
    if near is not None:                                     # where the expected point of the slide lies in the scene
        back = np.linalg.inv(np.asarray(result['homography'], float))
        nominal = [float(v) for v in cv2.perspectiveTransform(np.float32([[[near[0] * SIZE[0], near[1] * SIZE[1]]]]), back)[0, 0]]
    return {'t_us': t_us, 'found': True, 'markers': markers, 'target_score': score, 'target_valid': valid,
            'fraction': [round(float(f), 3) for f in fraction],
            'target_norm': [float(v) for v in result['target_norm']], 'target_scene': [float(v) for v in result['target_scene']],
            'near_norm': None if near is None else [float(near[0]), float(near[1])], 'nominal_scene': nominal}


class ScreenWatcher(threading.Thread):
    """Looks at the newest scene frame up to ``rate`` times a second, but only while ``want`` is set.

    ``latest`` is the last look (shown by the console); ``results`` keeps the last ones for the windows of a
    calibration. ``expect`` tells where the target should be, which makes the search five times cheaper.
    """

    def __init__(self, scene_frames, rate=ANALYZE_HZ):
        super().__init__(daemon=True, name='screen')
        self.queue = scene_frames.subscribe(); self.rate = rate
        self.lock = threading.Lock(); self.want = False; self.expect = None
        self.latest = None; self.results = deque(maxlen=int(KEEP_S * rate) + 10); self.last = 0.; self.size = None
        self.alive = True; self.scene_frames = scene_frames

    def stop(self):
        self.alive = False; self.scene_frames.unsubscribe(self.queue); self.join(timeout=2)

    def set_want(self, want):
        with self.lock: self.want = bool(want)

    def set_expect(self, near):
        with self.lock: self.expect = None if near is None else (float(near[0]), float(near[1]))

    def results_between(self, start_us, end_us):
        with self.lock: return [r for r in self.results if start_us <= r['t_us'] <= end_us]

    def run(self):
        while self.alive:
            try: frame = self.queue.get(timeout=.2)
            except queue.Empty: continue
            while True:                                       # only the newest frame matters
                try: frame = self.queue.get_nowait()
                except queue.Empty: break
            with self.lock: want, expect = self.want, self.expect
            if not want: continue
            now = time.perf_counter()
            if now - self.last < 1 / self.rate: continue
            self.last = now
            result = analyze(frame.data, expect, frame.t_us)
            with self.lock:
                self.latest = result; self.results.append(result)
