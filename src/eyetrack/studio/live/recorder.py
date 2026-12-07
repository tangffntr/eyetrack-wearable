"""Write the two live streams exactly as the phone app records them, so Part 1 can process them later."""
from __future__ import annotations
import threading
import time
from pathlib import Path

HEADER = 'frame,offset_bytes,size_bytes,host_batch_us,camera_pts_ticks\n'
QUEUE = 6000                 # frames a writer may fall behind by (50 s of eye frames) before frames are dropped


class Writer(threading.Thread):
    """One stream to one ``.mjpeg`` file with its frame index."""

    def __init__(self, folder, video, index, frames):
        super().__init__(daemon=True, name='record-' + video)
        self.hub, self.queue = frames, frames.subscribe(capacity=QUEUE)
        self.video, self.index = Path(folder) / video, Path(folder) / index
        self.frames = 0; self.size = 0; self.dropped = 0; self.first = self.last = None; self.expected = None

    def run(self):
        with self.video.open('wb') as video, self.index.open('w', newline='', encoding='utf8') as index:
            index.write(HEADER)
            while True:
                frame = self.queue.get()
                if frame is None: break                     # the sentinel that ends the recording
                if self.expected is not None and frame.seq > self.expected: self.dropped += frame.seq - self.expected
                self.expected = frame.seq + 1
                index.write(f'{self.frames + 1},{self.size},{len(frame.data)},{frame.t_us},-1\n')
                video.write(frame.data)
                self.frames += 1; self.size += len(frame.data); self.first = self.first or frame.t_us; self.last = frame.t_us

    def finish(self):
        self.hub.unsubscribe(self.queue); self.queue.put(None); self.join(timeout=30)

    def summary(self):
        seconds = None if self.first is None else (self.last - self.first) / 1e6
        return {'frames': self.frames, 'bytes': self.size, 'dropped': self.dropped, 'seconds': None if seconds is None else round(seconds, 2),
                'fps': None if not seconds else round(self.frames / seconds, 2)}


class Recorder:
    """Both streams of one session, in a new folder ``recordings/Live-dual-<time>``."""

    def __init__(self, folder, eye_frames, scene_frames):
        self.folder = Path(folder); self.eye = Writer(folder, 'eye.mjpeg', 'eye-frames.csv', eye_frames)
        self.scene = Writer(folder, 'environment.mjpeg', 'environment-frames.csv', scene_frames); self.started = None

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=False); self.started = time.time()
        self.eye.start(); self.scene.start()

    def stop(self, lines=()):
        """Close both files and write ``diagnostics.txt``; returns what was written."""
        self.eye.finish(); self.scene.finish()
        summary = {'folder': str(self.folder), 'started': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.started or time.time())),
                   'eye': self.eye.summary(), 'scene': self.scene.summary()}
        text = ['Live-dual recording written by the console of the standalone program.',
                f"started: {summary['started']}",
                'time basis: host reception time of each frame (host_batch_us, microseconds since the epoch), as in the phone recordings; '
                'camera timestamps are not known (-1)',
                f"eye: {summary['eye']['frames']} frames, {summary['eye']['bytes']} bytes, {summary['eye']['fps']} frames/s, {summary['eye']['dropped']} dropped",
                f"scene: {summary['scene']['frames']} frames, {summary['scene']['bytes']} bytes, {summary['scene']['fps']} frames/s, {summary['scene']['dropped']} dropped",
                *lines]
        (self.folder / 'diagnostics.txt').write_text('\n'.join(text) + '\n', encoding='utf8')
        return summary
