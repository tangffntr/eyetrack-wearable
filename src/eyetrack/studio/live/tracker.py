"""Pupil detection and mapping of the live eye stream."""
from __future__ import annotations
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from ...apply_calibration import map_sample
from ...detection import PupilDetector, detection_columns
from .hub import Hub

RING_S = 40.               # seconds of eye samples kept in memory, for the windows of a calibration
BATCH = 4                  # samples handed over together at most while the eye stream is behind


class Tracker(threading.Thread):
    """Takes the newest eye frame as soon as the previous one is done: decode, detect, map, hand the result on.

    Each sample is one dict for the page (``t`` in microseconds, ``s`` the status, ``x``/``y`` the mapped point in
    scene pixels when there is one, ``e`` the pupil ellipse when the detection is valid) and one row in the same
    form as the ``samples.csv`` of the offline detection, kept in :attr:`ring` for the calibration.
    """

    def __init__(self, eye_frames, detector_settings, gaze=None):
        super().__init__(daemon=True, name='tracker')
        self.queue = eye_frames.subscribe(); self.gaze = gaze if gaze is not None else Hub(200)
        self.detector = PupilDetector(detector_settings)
        self.model = None; self.hull = None; self.lock = threading.Lock()
        self.ring = deque(maxlen=int(RING_S * 240)); self.pending = []; self.frames = 0; self.valid = 0; self.marks = []
        self.alive = True; self.eye_frames = eye_frames

    def stop(self):
        """Stop processing; the thread ends once the current frame is done."""
        self.alive = False; self.eye_frames.unsubscribe(self.queue); self.join(timeout=2)

    def set_mapping(self, model, hull):
        with self.lock: self.model, self.hull = model, hull

    def mapping(self):
        with self.lock: return self.model

    def samples_between(self, start_us, end_us):
        """The stored rows whose arrival time lies in the window, oldest first."""
        with self.lock: rows = [r for r in self.ring if start_us <= r['host_batch_us'] <= end_us]
        return rows

    def rate(self):
        now = time.perf_counter()
        self.marks = [t for t in self.marks if now - t < 2.]
        return len(self.marks) / 2.

    def process(self, frame):
        gray = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None: return None, None
        result, status = self.detector.detect(gray, frame.t_us / 1e6)
        row = {'frame': frame.seq, 'host_batch_us': frame.t_us, 'status_2d': status, **detection_columns(result)}
        sample = {'t': frame.t_us, 's': status}
        if self.model is not None:
            point, status, _ = map_sample(self.model, row, self.hull)
            sample['s'] = status
            if point is not None: sample['x'], sample['y'] = float(point[0]), float(point[1])
        if row['status_2d'] == 'valid':
            sample['e'] = [float(row[k]) for k in ('pupil_x_px', 'pupil_y_px', 'ellipse_axis0_px', 'ellipse_axis1_px', 'ellipse_angle_deg')]
        return row, sample

    def run(self):
        while self.alive:
            try: frame = self.queue.get(timeout=.2)
            except queue.Empty: continue
            while True:                                       # only the newest frame matters
                try: frame = self.queue.get_nowait()
                except queue.Empty: break
            row, sample = self.process(frame)
            if row is None: continue
            with self.lock: self.ring.append(row)
            self.frames += 1; self.valid += row['status_2d'] == 'valid'; self.marks.append(time.perf_counter())
            self.pending.append(sample)
            if self.queue.empty() or len(self.pending) >= BATCH:   # caught up, or enough for one message
                self.gaze.publish(self.pending); self.pending = []
