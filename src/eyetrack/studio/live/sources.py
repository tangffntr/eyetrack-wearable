"""Where frames come from: a camera through FFmpeg, a recording played back, or pictures made to a known plan."""
from __future__ import annotations
import csv
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .hub import Frame, Hub
from .jpeg import JpegSplitter, host_time_us

FIRST_FRAME_S = 4.         # a capture that produces nothing by then is opened another way
CHUNK = 64 * 1024
# How the pixel format of a DirectShow device is chosen, in the order they are tried. The wording
# differs between FFmpeg versions; the first one that produces frames wins.
SELECTORS = (('-c:v', 'mjpeg'), ('-vcodec', 'mjpeg'), ('-pixel_format', 'mjpeg'))
FORMAT_LINE = re.compile(r'(?:vcodec|pixel_format|video_codec|codec)=(\w+)\s+min s=(\d+)x(\d+) fps=([\d.]+) max s=(\d+)x(\d+) fps=([\d.]+)')


def ffmpeg_path(explicit=None):
    """ffmpeg.exe to use: the one named on the command line, then the program's own tools\\ffmpeg, then the copy that
    comes with imageio-ffmpeg, then one on the PATH."""
    candidates = []
    if explicit: candidates.append(Path(explicit))
    candidates.append(Path(__file__).resolve().parents[4] / 'tools' / 'ffmpeg' / 'ffmpeg.exe')
    try:
        import imageio_ffmpeg
        candidates.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except Exception:
        pass
    if shutil.which('ffmpeg'): candidates.append(Path(shutil.which('ffmpeg')))
    for path in candidates:
        if path.is_file(): return str(path)
    raise FileNotFoundError('找不到 ffmpeg.exe。用分发包的话重新解压一次；从源码运行的话运行“安装.bat”重新安装依赖，或把 ffmpeg.exe 放进 tools\\ffmpeg\\。')


class Source:
    """A stream of JPEG frames on ``frames``. ``running`` says whether more are expected; ``error`` tells why they stopped."""
    kind = 'source'

    def __init__(self, capacity=4):
        self.frames = Hub(capacity); self.running = False; self.error = None; self.seq = 0; self.marks = []
        self.thread = None

    def _emit(self, data):
        self.seq += 1; self.marks.append(time.perf_counter())
        self.frames.publish(Frame(data, host_time_us(), self.seq))

    def rate(self):
        """Frames per second over the last two seconds."""
        now = time.perf_counter(); del self.marks[:-600]
        self.marks = [t for t in self.marks if now - t < 2.]
        return len(self.marks) / 2.

    def start(self):
        self.running = True; self.started = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, daemon=True, name=self.kind); self.thread.start()

    def stop(self):
        self.running = False
        if self.thread: self.thread.join(timeout=3); self.thread = None

    def _loop(self):
        raise NotImplementedError


def _ffmpeg(ffmpeg, arguments, timeout=30):
    """Run FFmpeg once and return what it wrote to stderr, where it lists devices and formats."""
    done = subprocess.run([ffmpeg, '-hide_banner', '-nostdin', *arguments], capture_output=True, timeout=timeout)
    return done.stderr.decode('utf-8', 'replace')


def list_cameras(ffmpeg):
    """Video devices DirectShow knows, each with the formats it advertises (MJPG first, largest first)."""
    listing = _ffmpeg(ffmpeg, ['-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'])
    names = [name for name, kind in re.findall(r'"([^"\n]+)" \((video|audio|none)\)', listing) if kind == 'video']
    cameras = []
    for name in names:
        formats = []
        for line in _ffmpeg(ffmpeg, ['-list_options', 'true', '-f', 'dshow', '-i', 'video=' + name]).splitlines():
            m = FORMAT_LINE.search(line)
            if m: formats.append({'codec': m[1].lower(), 'size': [int(m[2]), int(m[3])], 'fps': [float(m[4]), float(m[7])]})
        formats.sort(key=lambda f: (f['codec'] != 'mjpeg', -f['size'][0] * f['size'][1], -max(f['fps'])))
        cameras.append({'name': name, 'formats': formats})
    return cameras


def usb_ids():
    """USB vendor and product of every present camera, by the name DirectShow uses; empty when it cannot be read."""
    script = '[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-PnpDevice -PresentOnly | Where-Object { $_.Class -eq "Camera" -or $_.Class -eq "Image" } | ' \
             'Select-Object FriendlyName, InstanceId | ConvertTo-Json -Compress'
    try:
        done = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', script], capture_output=True, timeout=30)
        rows = re.findall(r'"FriendlyName":\s*"([^"]*)",\s*"InstanceId":\s*"([^"]*)"', done.stdout.decode('utf-8-sig', 'replace'))
        found = {}
        for name, instance in rows:
            m = re.search(r'VID_([0-9A-F]{4})(?:&|\\u0026)PID_([0-9A-F]{4})', instance, re.I)      # & comes back JSON-escaped
            if m: found.setdefault(name, f'{m[1]}:{m[2]}')
        return found
    except (OSError, subprocess.SubprocessError):
        return {}


def best_mode(formats, want_fps=None):
    """The largest MJPEG format of a device, or None; the one nearest ``want_fps`` when several share the size."""
    mjpeg = [f for f in formats if f['codec'] == 'mjpeg']
    if not mjpeg: return None
    area = max(f['size'][0] * f['size'][1] for f in mjpeg)
    same = [f for f in mjpeg if f['size'][0] * f['size'][1] == area]
    if want_fps: same.sort(key=lambda f: abs(max(f['fps']) - want_fps))
    else: same.sort(key=lambda f: -max(f['fps']))
    return {'size': same[0]['size'], 'fps': max(same[0]['fps'])}


def eye_mode(formats):
    """The format the eye camera is read with: 120 frames a second where it has them, otherwise the largest."""
    mjpeg = [f for f in formats if f['codec'] == 'mjpeg']
    fast = [f for f in mjpeg if max(f['fps']) >= 100]
    if fast:
        top = max(max(f['fps']) for f in fast)
        return {'size': min(f['size'] for f in fast if max(f['fps']) == top), 'fps': top}
    return best_mode(formats)


def describe_cameras(cameras, scene_name='HBVCAM Camera', eye_name='USB Camera'):
    """The list the console shows: each device with a guessed role, the format it will be read with, and its MJPEG formats."""
    roles = {}
    for camera, role in ((scene_name, 'scene'), (eye_name, 'eye')):
        if any(c['name'] == camera for c in cameras): roles[camera] = role
    for c in cameras:                                                 # 120 frames/s marks the eye camera
        if c['name'] not in roles and any(f['codec'] == 'mjpeg' and max(f['fps']) >= 100 for f in c['formats']): roles[c['name']] = 'eye'
    rest = [c for c in cameras if c['name'] not in roles]
    rest.sort(key=lambda c: -(best_mode(c['formats']) or {'size': [0, 0]})['size'][0])
    for role in ('scene', 'eye'):                                     # what is left fills the roles nobody has taken, the biggest picture first
        if rest and role not in roles.values(): roles[rest.pop(0)['name']] = role
    ids = usb_ids()
    out = []
    for c in cameras:
        chosen = eye_mode(c['formats']) if roles.get(c['name']) == 'eye' else best_mode(c['formats'])
        out.append({'name': c['name'], 'role': roles.get(c['name'], ''), 'usb': ids.get(c['name'], ''), 'mode': chosen,
                    'modes': [f"{f['size'][0]}×{f['size'][1]} MJPEG {max(f['fps']):g} 帧/秒" for f in c['formats'] if f['codec'] == 'mjpeg']})
    return out


def ffmpeg_command(ffmpeg, name, size, fps, selector):
    return [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-rtbufsize', '100M', '-f', 'dshow', *selector,
            '-video_size', f'{size[0]}x{size[1]}', '-framerate', f'{fps:g}', '-i', 'video=' + name, '-an', '-c:v', 'copy', '-f', 'mjpeg', 'pipe:1']


class FFmpegSource(Source):
    """One camera read by an FFmpeg process: DirectShow input, MJPEG passed through untouched, frames on its stdout."""
    kind = 'camera'

    def __init__(self, ffmpeg, name, size, fps):
        super().__init__(capacity=3)
        self.ffmpeg, self.name, self.size, self.fps = ffmpeg, name, size, fps
        self.process = None; self.selector = None; self.stderr = ''; self.first = threading.Event()

    def start(self):
        """Open the camera; the first wording of the format option that yields a frame is kept."""
        failure = ''
        for selector in SELECTORS:
            self.first.clear(); self.stderr = ''
            try:
                self.process = subprocess.Popen(ffmpeg_command(self.ffmpeg, self.name, self.size, self.fps, selector),
                                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=CHUNK)
            except OSError as error:
                raise RuntimeError(f'无法运行 ffmpeg：{error}') from None
            threading.Thread(target=self._drain, daemon=True).start()
            threading.Thread(target=self._read, daemon=True).start()
            deadline = time.perf_counter() + FIRST_FRAME_S
            while not self.first.wait(.1):
                if self.process.poll() is not None or time.perf_counter() > deadline: break     # gone, or silent
            if self.first.is_set():
                self.selector = selector; self.running = True; return
            failure = failure or self._stderr_text()
            self._close()
        raise RuntimeError(f'相机“{self.name}”没有送出 {self.size[0]}×{self.size[1]} MJPEG 画面。' + (f' ffmpeg：{failure[-300:]}' if failure else ''))

    def _stderr_text(self):
        for _ in range(40):                       # the thread collecting FFmpeg's messages may still be reading
            if self.stderr or not (self.process and self.process.poll() is None): break
            time.sleep(.05)
        return self.stderr.strip()

    def _drain(self):
        process = self.process
        if process and process.stderr:
            try: self.stderr = process.stderr.read().decode('utf-8', 'replace')
            except (OSError, ValueError): pass

    def _read(self):
        process, splitter, first = self.process, JpegSplitter(), True
        try:
            for chunk in iter(lambda: process.stdout.read(CHUNK), b''):
                for data in splitter.feed(chunk):
                    self._emit(data)
                    if first: first = False; self.first.set()
        except (OSError, ValueError):
            pass
        if self.running:                       # stopped by itself: the camera was unplugged or could not keep up
            self.error = self.stderr.strip() or '相机画面中断了：检查相机的连接，或换一个 USB 口。'
            self.running = False

    def stop(self):
        was_running = self.running; self.running = False
        self._close()
        if self.thread: self.thread.join(timeout=3); self.thread = None
        return was_running

    def _close(self):
        process, self.process = self.process, None
        if not process: return
        try: process.kill()                   # its end of the pipe closes with it, so the reading thread is released
        except OSError: pass
        try: process.wait(timeout=3)
        except subprocess.SubprocessError: pass
        for stream in (process.stdout, process.stderr):
            try: stream.close()
            except (OSError, ValueError): pass


class ReplaySource(Source):
    """One stream of a recorded session played back at its own pace, over and over, as the camera delivered it."""
    kind = 'replay'

    def __init__(self, recording, video, index, every=1):
        super().__init__(capacity=3)
        self.path, self.index, self.every, self.started = Path(recording) / video, Path(recording) / index, every, 0.
        self.items = self._load()

    def _load(self):
        with self.index.open(encoding='utf-8-sig', newline='') as f:
            return [(int(r['offset_bytes']), int(r['size_bytes']), int(r['host_batch_us'])) for r in csv.DictReader(f)][::self.every]

    def _loop(self):
        """Publish every item when its moment in the recording comes round."""
        first = self.items[0][2]; span = max(.05, (self.items[-1][2] - first) / 1e6); index = 0; previous = -1.
        with self.path.open('rb') as stream:
            while self.running:
                position = (time.perf_counter() - self.started) % span
                if position < previous: index = 0                                # the recording starts over
                previous = position
                if index >= len(self.items): time.sleep(.002); continue
                wait = (self.items[index][2] - first) / 1e6 - position
                if wait > .0012: time.sleep(wait - .001); continue              # not due yet
                if wait < -.25: index += 1; continue                            # far behind after a stall: let that frame go
                offset, size, _ = self.items[index]
                stream.seek(offset); self._emit(stream.read(size)); index += 1
