"""Pupil detection and mapping of the live eye stream."""
from __future__ import annotations
import queue
import threading
import time
from collections import deque
from functools import partial

import cv2
import numpy as np

from ...apply_calibration import map_sample
from ...detection import PupilDetector, detection_columns
from ...parallel import pipelined, worker_count
from .hub import Hub

RING_S = 40.               # seconds of eye samples kept in memory, for the windows of a calibration
BATCH = 4                  # samples handed over together at most while the eye stream is behind
QUEUE = 120                # eye frames that may wait for this thread (a second of them); more are never seen here
HELD = (6000, 128 << 20)   # frames passed over that may wait for a calibration, and the bytes they may take
POOL_OVER = 400            # frames passed over beyond which processes (see eyetrack.parallel) are faster than this thread
POOL_WORKERS = 4           # processes for them: more would only cost start-up time and memory
CHUNK = 240                # frames handed to one process of the pool at a time


def look(detector, frame):
    """The detection row of one eye frame, in the form of the ``samples.csv`` of the offline detection; None when
    the frame cannot be decoded."""
    gray = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None: return None
    result, status = detector.detect(gray, frame.t_us / 1e6)
    return {'frame': frame.seq, 'host_batch_us': frame.t_us, 'status_2d': status, **detection_columns(result)}


def rows_of(settings, frames):
    """Rows of eye frames that were not looked at as they came: the same detection the live thread gives."""
    detector = PupilDetector(settings)
    rows = []
    for frame in frames:
        row = look(detector, frame)
        if row is not None: rows.append(row)
    return rows


def detect(settings, frames):
    """``rows_of`` for frames that waited; many of them are split over a pool of processes."""
    if len(frames) <= POOL_OVER: return rows_of(settings, frames)
    rows = []
    for part in pipelined([frames[i:i + CHUNK] for i in range(0, len(frames), CHUNK)], partial(rows_of, settings), min(POOL_WORKERS, worker_count())):
        rows += part
    return rows


class Held:
    """Eye frames the live thread passed over, kept for the windows of a calibration: at most so many of them and
    so many bytes in all, the oldest given up first."""

    def __init__(self, count, size):
        self.count, self.size_limit = count, size; self.lock = threading.Lock(); self.frames = deque(); self.size = 0

    def append(self, frame):
        with self.lock:
            self.frames.append(frame); self.size += len(frame.data)
            while len(self.frames) > 1 and (len(self.frames) > self.count or self.size > self.size_limit):
                self.size -= len(self.frames.popleft().data)

    def take(self, windows):
        """The frames whose arrival time lies in any of the ``windows`` (start and end in microseconds); nothing is
        left here afterwards."""
        with self.lock: frames, self.frames, self.size = list(self.frames), deque(), 0
        return [f for f in frames if any(lo <= f.t_us <= hi for lo, hi in windows)]


class Tracker(threading.Thread):
    """Takes the newest eye frame as soon as the previous one is done: decode, detect, map, hand the result on.
    What cannot keep up with the camera is passed over; while a calibration runs those frames are kept
    (:meth:`hold`) and looked at when it is over (:meth:`fill`), so its windows lose nothing.

    Each sample is one dict for the page (``t`` in microseconds, ``s`` the status, ``x``/``y`` the mapped point in
    scene pixels when there is one, ``e`` the pupil ellipse when the detection is valid) and one row in the same
    form as the ``samples.csv`` of the offline detection, kept in :attr:`ring` for the calibration.
    """

    def __init__(self, eye_frames, detector_settings, gaze=None):
        super().__init__(daemon=True, name='tracker')
        self.queue = eye_frames.subscribe(capacity=QUEUE); self.gaze = gaze if gaze is not None else Hub(200)
        self.detector = PupilDetector(detector_settings); self.settings = detector_settings
        self.model = None; self.hull = None; self.lock = threading.Lock()
        self.ring = deque(maxlen=int(RING_S * 240)); self.pending = []; self.frames = 0; self.valid = 0; self.marks = []
        self.alive = True; self.eye_frames = eye_frames; self.held = None

    def stop(self):
        """Stop processing; the thread ends once the current frame is done."""
        self.alive = False; self.eye_frames.unsubscribe(self.queue); self.join(timeout=2)

    def set_mapping(self, model, hull):
        with self.lock: self.model, self.hull = model, hull

    def mapping(self):
        with self.lock: return self.model

    def hold(self, on):
        """From now on keep the frames that are passed over (``on``), for the windows of a calibration; forget
        them (``off``)."""
        with self.lock: self.held = Held(*HELD) if on else None

    def fill(self, windows):
        """Put in the ring the rows of the passed-over frames that arrived inside any of the ``windows`` (start
        and end in microseconds), so that the windows hold every frame that came in them, however far behind this
        thread was. Returns how many rows were added."""
        with self.lock: held, self.held = self.held, None
        if held is None: return 0
        rows = detect(self.settings, held.take(windows))
        with self.lock: self.ring.extend(rows)
        return len(rows)

    def samples_between(self, start_us, end_us):
        """The stored rows whose arrival time lies in the window, in the order the frames came."""
        with self.lock: rows = [r for r in self.ring if start_us <= r['host_batch_us'] <= end_us]
        return sorted(rows, key=lambda r: (r['host_batch_us'], r['frame']))

    def rate(self):
        now = time.perf_counter()
        self.marks = [t for t in self.marks if now - t < 2.]
        return len(self.marks) / 2.

    def process(self, frame):
        row = look(self.detector, frame)
        if row is None: return None, None
        sample = {'t': frame.t_us, 's': row['status_2d']}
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
            while True:                                       # only the newest frame matters for the page
                try: newer = self.queue.get_nowait()
                except queue.Empty: break
                held = self.held
                if held is not None: held.append(frame)       # passed over: it may still count for a calibration
                frame = newer
            row, sample = self.process(frame)
            if row is None: continue
            with self.lock: self.ring.append(row)
            self.frames += 1; self.valid += row['status_2d'] == 'valid'; self.marks.append(time.perf_counter())
            self.pending.append(sample)
            if self.queue.empty() or len(self.pending) >= BATCH:   # caught up, or enough for one message
                self.gaze.publish(self.pending); self.pending = []
