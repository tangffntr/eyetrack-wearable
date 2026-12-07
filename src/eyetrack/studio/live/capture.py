"""The two streams and everything derived from them, for as long as capture runs."""
from __future__ import annotations
import queue
import threading
import time

import cv2
import numpy as np

from .hub import Hub
from .screen import ScreenWatcher
from .tracker import Tracker

THUMB_EVERY = 4             # the eye picture in the console: every fourth eye frame, about 30 a second


class Tapper(threading.Thread):
    """Counts the frames of one stream, reads the image size from the first one and hands every ``every``-th to ``out``."""

    def __init__(self, frames, out=None, every=0):
        super().__init__(daemon=True)
        self.hub, self.queue = frames, frames.subscribe(); self.out = out; self.every = every
        self.count = 0; self.size = None; self.alive = True

    def run(self):
        while self.alive:
            try: frame = self.queue.get(timeout=.2)
            except queue.Empty: continue
            self.count += 1
            if self.count == 1:
                image = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is not None: self.size = [int(image.shape[1]), int(image.shape[0])]
            if self.out is not None and self.every and self.count % self.every == 0: self.out.publish(frame)

    def stop(self):
        self.alive = False; self.hub.unsubscribe(self.queue); self.join(timeout=2)


class Capture:
    """Owns the two sources and the threads that work on their frames. Started and stopped as a whole."""

    def __init__(self, detector_settings):
        self.detector_settings = detector_settings
        self.scene = self.eye = self.synthetic = self.tracker = self.watcher = None
        self.gaze = Hub(200); self.thumb = Hub(2); self.tappers = []; self.recorder = None
        self.started = 0.; self.source = 'camera'

    @property
    def running(self):
        return bool(self.scene and self.eye and self.scene.running and self.eye.running)

    def start(self, scene, eye, synthetic=None, source='camera'):
        """Open both sources and start the work on their frames. Nothing is left running if the second source fails."""
        self.scene, self.eye, self.synthetic, self.source = scene, eye, synthetic, source
        scene.start()
        try: eye.start()
        except Exception:
            scene.stop(); self.scene = self.eye = None; raise
        self.tracker = Tracker(eye.frames, self.detector_settings, self.gaze); self.tracker.start()
        self.watcher = ScreenWatcher(scene.frames); self.watcher.start()
        self.tappers = [Tapper(eye.frames, self.thumb, THUMB_EVERY), Tapper(scene.frames)]
        for tapper in self.tappers: tapper.start()
        self.started = time.time()

    def stop(self):
        """Stop the recorder first so it loses nothing, then the workers, then the sources."""
        summary = None
        if self.recorder: summary = self.recorder.stop(self.notes); self.recorder = None
        for tapper in self.tappers: tapper.stop()
        self.tappers = []
        for worker in (self.watcher, self.tracker):
            if worker: worker.stop()
        self.watcher = self.tracker = None
        if self.synthetic: self.synthetic.stop()
        else:
            for source in (self.scene, self.eye):
                if source: source.stop()
        self.scene = self.eye = self.synthetic = None

    notes = ()

    def set_record(self, on, folder=None):
        """Start or stop writing the streams; returns the recorder's folder (started) or its summary (stopped)."""
        if on and not self.recorder:
            from .recorder import Recorder
            self.recorder = Recorder(folder, self.eye.frames, self.scene.frames); self.recorder.start()
            return str(folder)
        if not on and self.recorder:
            recorder, self.recorder = self.recorder, None
            return recorder.stop(self.notes)
        return None

    def snapshot(self):
        scene, eye = self.scene, self.eye
        eye_tap = self.tappers[0] if self.tappers else None; scene_tap = self.tappers[1] if len(self.tappers) > 1 else None
        errors = [s.error for s in (scene, eye) if s is not None and s.error]
        return {'running': self.running,
                'scene_fps': round(scene.rate(), 1) if scene is not None else 0., 'eye_fps': round(eye.rate(), 1) if eye is not None else 0.,
                'eye_detected_fps': round(self.tracker.rate(), 1) if self.tracker else 0.,
                'scene_size': scene_tap.size if scene_tap else None, 'eye_size': eye_tap.size if eye_tap else None,
                'source': self.source, 'seconds': round(time.time() - self.started, 1) if self.started else 0.,
                'error': '；'.join(errors) or None}
