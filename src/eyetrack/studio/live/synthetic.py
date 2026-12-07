"""A wearer, a screen and an eye made to a known plan, so the live path can be tested without cameras.

The screen is the calibration slide, drawn as the console draws it, seen at an angle in a dim room.
``look(x, y)`` shows the ring at that place of the slide and, a little later, moves the pupil as a wearer
fixating it would. The plan is known: ``truth`` gives a slide point in scene pixels and ``forward`` the
pupil position a scene point would produce. The scene frames come at one rate and the eye frames at another.
"""
from __future__ import annotations
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .sources import Source

SLIDE = (1280, 720)                       # 13.333 x 7.5 inches at 96 pixels per inch
IN_PER_WIDTH = 13.333333
CORNERS = ((.03, .055), (.97, .055), (.97, .945), (.03, .945))
SIZE = {'corner_white': .17, 'corner_black': .085, 'ring': .18, 'ring_white': .105, 'ring_dot': .037}
SCREEN = ((118, 84), (842, 62), (880, 476), (96, 452))      # the slide's corners in a 960 x 540 scene image
REFERENCE = (960, 540)
SACCADE_S = .07                           # how long the eye takes to get there, once it starts
EYE_AFFINE = np.array([[.09, .02], [.02, -.11]])          # scene pixels relative to the centre -> eye pixels


def slide_image(target=None, background=150):
    """The calibration slide: grey, four corner marks and, with ``target`` = (x, y) in slide fractions, a ring."""
    w, h = SLIDE; u = w / IN_PER_WIDTH
    image = np.full((h, w), background, np.uint8)
    for x, y in CORNERS:
        cx, cy = round(x * w), round(y * h); a = round(SIZE['corner_white'] * u); b = max(1, round(SIZE['corner_black'] * u))
        cv2.rectangle(image, (cx - a // 2, cy - a // 2), (cx + a // 2, cy + a // 2), 255, -1)
        cv2.rectangle(image, (cx - b // 2, cy - b // 2), (cx + b // 2, cy + b // 2), 16, -1)
    if target:
        cx, cy = round(target[0] * w), round(target[1] * h)
        for name, shade in (('ring', 16), ('ring_white', 255), ('ring_dot', 16)):
            cv2.circle(image, (cx, cy), max(1, round(SIZE[name] * u / 2)), shade, -1, cv2.LINE_AA)
    return image


def ease(t):
    return 1 - (1 - t) ** 3


class SyntheticSource:
    kind = 'synthetic'

    def __init__(self, scene_size=REFERENCE, eye_size=(320, 240), scene_fps=30., eye_fps=120., reaction_s=.15, blink_s=4., seed=0):
        self.scene, self.eye = Source(4), Source(4)
        self.size, self.eye_size, self.scene_fps, self.eye_fps = tuple(scene_size), tuple(eye_size), scene_fps, eye_fps
        self.reaction_s, self.blink_s, self.seed = reaction_s, blink_s, seed
        k = (self.size[0] / REFERENCE[0], self.size[1] / REFERENCE[1])
        corners = np.float32([[x * k[0], y * k[1]] for x, y in SCREEN])
        self.homography = cv2.getPerspectiveTransform(np.float32([[0, 0], [SLIDE[0] - 1, 0], [SLIDE[0] - 1, SLIDE[1] - 1], [0, SLIDE[1] - 1]]), corners)
        self.centre = np.array(self.size, float) / 2; self.offset = np.array(self.eye_size, float) / 2
        rng = np.random.default_rng(seed)
        room = cv2.resize(rng.integers(0, 255, (15, 24), dtype=np.uint8), self.size, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        shade = np.clip(22 + room * .07, 0, 255)
        self.background = np.stack([shade * .92, shade * .97, shade], -1).astype(np.uint8)          # a dim, slightly blue room
        ys, xs = np.mgrid[0:self.size[1], 0:self.size[0]].astype(np.float32)
        self.light = 1 - .07 * (((xs - self.centre[0]) / self.size[0]) ** 2 + ((ys - self.centre[1]) / self.size[1]) ** 2)
        self.lock = threading.Lock(); self.target = None; self.moves = []; self.rest = self.offset.copy(); self.wander = np.zeros(2)
        self.slide = cv2.cvtColor(slide_image(), cv2.COLOR_GRAY2BGR); self.drawn = None; self.pupil = self.offset.copy(); self.closed = False
        self.last_eye = 0.
        self.scene._loop, self.eye._loop = self.run_scene, self.run_eye

    def look(self, x_norm, y_norm=None):
        """Show the ring at a place of the slide (``look(None)``: no ring); the eye follows after a reaction time."""
        with self.lock:
            self.target = None if x_norm is None else (float(x_norm), float(y_norm))
            if self.target is not None:
                start = time.perf_counter() + self.reaction_s
                self.moves = [(start, start + SACCADE_S, self.rest.copy(), self.forward(self.truth(*self.target)))]

    def truth(self, x_norm, y_norm):
        """Where a point of the slide lies in the scene image."""
        point = cv2.perspectiveTransform(np.float32([[[x_norm * SLIDE[0], y_norm * SLIDE[1]]]]), self.homography)[0, 0]
        return (float(point[0]), float(point[1]))

    def forward(self, scene_xy):
        """The pupil position (eye pixels) this wearer has when looking at ``scene_xy`` (scene pixels)."""
        return EYE_AFFINE @ (np.asarray(scene_xy, float) - self.centre) + self.offset

    def start(self):
        self.scene.start(); self.eye.start()

    def stop(self):
        self.scene.stop(); self.eye.stop()

    @property
    def running(self):
        return self.scene.running or self.eye.running

    def _pupil(self, now, dt):
        """Where the pupil is: part-way through a saccade when one is under way, plus a slow drift."""
        with self.lock:
            moves = list(self.moves)
        for start, end, origin, goal in moves:
            if now >= start:
                if now < end:
                    return origin + (goal - origin) * ease((now - start) / (end - start))
                with self.lock:
                    self.moves = [m for m in self.moves if m[0] != start]; self.rest = goal
                return goal + self.wander
        return self.rest + self.wander

    def _eye_image(self, pupil, closed):
        x, y = (int(round(v)) for v in pupil)
        image = np.full(self.eye_size[::-1], 118, np.uint8)                       # skin
        if closed:
            cv2.ellipse(image, (x, y), (74, 26), 0, 0, 360, 150, -1, cv2.LINE_AA)  # the closed lids
            cv2.line(image, (x - 60, y + 2), (x + 60, y + 2), 60, 2, cv2.LINE_AA)
        else:
            cv2.ellipse(image, (x, y), (74, 52), 0, 0, 360, 205, -1, cv2.LINE_AA)  # the opening between the lids
            cv2.circle(image, (x, y), 44, 96, -1, cv2.LINE_AA)                     # iris
            cv2.circle(image, (x, y), 17, 12, -1, cv2.LINE_AA)                     # pupil
            cv2.circle(image, (x - 14, y - 12), 5, 235, -1, cv2.LINE_AA)           # a small highlight
        return cv2.GaussianBlur(image, (0, 0), 1.)

    def _scene_image(self, rng):
        with self.lock: target = self.target
        if target != self.drawn: self.slide = cv2.cvtColor(slide_image(target), cv2.COLOR_GRAY2BGR); self.drawn = target
        image = self.background.copy()
        cv2.warpPerspective(self.slide, self.homography, self.size, image, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        image = np.rint(np.clip(image.astype(np.float32) * self.light[..., None] + rng.normal(0., 2., (*self.size[::-1], 1)), 0, 255)).astype(np.uint8)
        return cv2.GaussianBlur(image, (0, 0), .6)

    def _encode(self, image):
        return cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    def run_scene(self):
        """Emit scene frames at the scene rate until the source stops; meant to run as ``scene._loop``."""
        period = 1 / self.scene_fps; due = time.perf_counter(); rng = np.random.default_rng(self.seed + 1)
        while self.scene.running:
            self.scene._emit(self._encode(self._scene_image(rng)))
            due += period; delay = due - time.perf_counter()
            if delay > 0: time.sleep(delay)
            else: due = time.perf_counter()

    def run_eye(self):
        """Emit eye frames at the eye rate until the source stops; the pupil drifts a little and the eye blinks."""
        period = 1 / self.eye_fps; due = time.perf_counter(); last = due; rng = np.random.default_rng(self.seed + 2)
        while self.eye.running:
            now = time.perf_counter(); dt = min(.05, now - last); last = now
            self.wander += -self.wander * dt / .25 + rng.normal(0., 1., 2) * math.sqrt(dt) * 1.9     # a slow drift of about 0.6 px
            self.pupil = self._pupil(now, dt); self.closed = self.blink_s > 0 and now % self.blink_s < .12
            self.eye._emit(self._encode(self._eye_image(self.pupil, self.closed))); self.last_eye = time.perf_counter()
            due += period; delay = due - time.perf_counter()
            if delay > 0: time.sleep(delay)
            else: due = time.perf_counter()


def write_recording(folder, hold_s=1.2, gap_s=.2, prepare_s=1., task_s=2., scene_size=(640, 360), scene_fps=20., eye_fps=60., seed=0):
    """A whole session on disk in the layout of a phone recording, made to the same plan: the live schedule on the
    screen (saved beside it as ``live_calibration.json``), then ``task_s`` seconds of free viewing. Tests of the
    offline part run on it. Returns the folder."""
    import csv
    schedule = json.loads((Path(__file__).resolve().parents[1] / 'schedule.json').read_text(encoding='utf8'))
    source = SyntheticSource(scene_size, (320, 240), scene_fps, eye_fps, seed=seed); rng = np.random.default_rng(seed)
    moves = []; t = 0.
    for slide in schedule['slides']:                              # when the eye sets off for each target
        slide['duration_s'] = prepare_s if slide['role'] == 'prepare_not_fit' else hold_s; slide['gap_s'] = 0. if slide['role'] == 'prepare_not_fit' else gap_s
        moves.append((t + source.reaction_s, source.forward(source.truth(slide['x_norm'], slide['y_norm'])))); t += slide['duration_s'] + slide['gap_s']
    wander = np.random.default_rng(seed + 9).uniform(.2, .8, (int(task_s / .5) + 2, 2))
    for k in range(len(wander)): moves.append((t + k * .5, source.forward(source.truth(*wander[k]))))
    end = t + task_s; base = 1_800_000_000_000_000

    def pupil(at):
        origin = source.offset; goal = origin; start = 0.
        for begin, destination in moves:
            if at < begin: break
            origin, goal, start = goal, np.asarray(destination), begin
        return origin + (goal - origin) * ease(min(1., (at - start) / SACCADE_S)) if at >= start else origin

    def shown(at):
        start = 0.
        for slide in schedule['slides']:
            if start <= at < start + slide['duration_s']: return (slide['x_norm'], slide['y_norm'])
            start += slide['duration_s'] + slide['gap_s']
        return None

    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    def write(name, frames):
        offset = 0
        with (folder / name).open('wb') as video, (folder / name.replace('.mjpeg', '-frames.csv')).open('w', newline='', encoding='utf8') as index:
            writer = csv.writer(index); writer.writerow(['frame', 'offset_bytes', 'size_bytes', 'host_batch_us', 'camera_pts_ticks'])
            for n, (at, data) in enumerate(frames, 1):
                video.write(data); writer.writerow([n, offset, len(data), base + int(at * 1e6), -1]); offset += len(data)
    def scene_frame(at):
        source.target = shown(at)
        return source._encode(source._scene_image(rng))
    write('environment.mjpeg', ((k / scene_fps, scene_frame(k / scene_fps)) for k in range(int(end * scene_fps))))
    write('eye.mjpeg', ((k / eye_fps, source._encode(source._eye_image(pupil(k / eye_fps) + rng.normal(0, .4, 2), False))) for k in range(int(end * eye_fps))))
    schedule['slides'] = [dict(s, shown_at_us=None) for s in schedule['slides']]; schedule['note'] = 'synthetic recording for tests'
    (folder / 'live_calibration.json').write_text(json.dumps(schedule, ensure_ascii=False, indent=2), encoding='utf8')
    return folder
