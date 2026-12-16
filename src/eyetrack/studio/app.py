"""The standalone program: a local web console for the offline videos and the live preview.

    .venv\\Scripts\\python.exe -m eyetrack.studio.app [--port 8765] [--no-browser]
        [--synthetic] [--replay-scene RECORDING] [--replay-eye RECORDING] [--ffmpeg PATH]

Only this machine can reach it. The live part takes both cameras through FFmpeg; without cameras, ``--synthetic``
runs it on pictures made to a known plan, and ``--replay-scene`` / ``--replay-eye`` play a recorded stream back as if
it were a camera. Double-click ``启动.bat`` to start it the usual way. In the distribution (``tools/build_portable.py``)
the same interpreter is ``runtime\\python.exe``, which comes with everything the program needs.
"""
from __future__ import annotations
import argparse
import json
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from .live import calibration as live
from .live.capture import Capture
from .live.sources import FFmpegSource, ReplaySource, best_mode, describe_cameras, eye_mode, ffmpeg_path, list_cameras
from .live.synthetic import SyntheticSource
from .offline import JobError, OfflineJob

WEB = Path(__file__).resolve().parents[1] / 'web'
JOB_ERRORS = (JobError, TypeError, ValueError, OSError, zipfile.BadZipFile)

DEFAULT_SETTINGS = {'radius': 72., 'follow_speed': 12., 'trail_ms': 200., 'glow': 32., 'wobble': 6., 'eye_inset': False, 'readouts': False}
SCENE_CAMERA, EYE_CAMERA = 'HBVCAM Camera', 'USB Camera'
RATE_CHECK_S = 4.           # a camera's frame rate is judged once capture has run this long
SLOW_SHARE = .6             # below this share of the frame rate its format promised, a camera is said to be slow
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
        '.jpg': 'image/jpeg', '.png': 'image/png', '.mp4': 'video/mp4', '.json': 'application/json; charset=utf-8',
        '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'}
ASCII_FALLBACK = {'眼动数据': 'eye-movement-data'}     # download names for browsers that read only ASCII


def _source_label(source):
    """A stream source for the recording's diagnostics: the camera's name, or the kind of the generated or replayed pictures."""
    parts = [getattr(source, 'name', '') or type(source).__name__]
    if getattr(source, 'size', None): parts.append('x'.join(str(int(v)) for v in source.size))
    if getattr(source, 'fps', None): parts.append(f'{source.fps:g} 帧/秒')
    return ' '.join(parts)


class Studio:
    """Everything the page reads or changes: cameras, capture, screen check, calibration, the record switch, Part 1."""

    def __init__(self, root, ffmpeg=None, synthetic=False, replay_scene=None, replay_eye=None):
        self.root = Path(root); self.ffmpeg = ffmpeg; self.synthetic_on = synthetic
        self.replay = {'scene': replay_scene, 'eye': replay_eye}
        self.detector = json.loads((self.root / 'configs' / 'eye_experiment.json').read_text(encoding='utf8'))['detector_2d']
        self.schedule = live.load_schedule(Path(__file__).with_name('schedule.json'))
        self.offline = OfflineJob(self.root, ffmpeg=ffmpeg)
        self.lock = threading.RLock(); self.log = []
        self.capture = None; self.calibration = None; self.synthetic = None
        self.cameras = []; self.formats = {}; self.checked = False; self.checking = False
        self.settings = dict(DEFAULT_SETTINGS); self.record = False; self.recording = None; self.active_mapping = None; self.announced = None
        self.seen = None; self.monitoring = True; self.rated = False

    def note(self, text):
        with self.lock: self.log.append(f'{time.strftime("%H:%M:%S")}  {text}'); del self.log[:-60]

    # ---------- cameras and capture ----------
    def check_cameras(self):
        """List the video devices with their formats; a few seconds, since FFmpeg and PowerShell are asked."""
        try:
            found = list_cameras(self.ffmpeg)
        except (OSError, subprocess.SubprocessError) as error:
            return {'ok': False, 'error': f'没能列出相机：{error}'}
        self.cameras = describe_cameras(found, SCENE_CAMERA, EYE_CAMERA); self.formats = {c['name']: c['formats'] for c in found}; self.checked = True
        self.note(f'检查相机：找到 {len(self.cameras)} 路视频设备' + ('，没有找到相机。把眼镜上的两路相机接到电脑后再检查。' if not self.cameras else ''))
        return {'ok': True, 'cameras': self.cameras}

    def sources(self, scene_name, eye_name):
        """The two sources for a capture: synthetic pictures, a recording played back, or a camera."""
        if self.synthetic_on:
            self.synthetic = SyntheticSource(); return self.synthetic.scene, self.synthetic.eye, 'synthetic'
        sources = []
        for role, name in (('scene', scene_name), ('eye', eye_name)):
            if self.replay[role]:
                folder = self.root / self.replay[role]
                sources.append(ReplaySource(folder, 'environment.mjpeg' if role == 'scene' else 'eye.mjpeg',
                                            'environment-frames.csv' if role == 'scene' else 'eye-frames.csv')); continue
            if not name: raise ValueError('没有可用的画面来源：请检查相机并选择设备。')
            formats = self.formats.get(name, [])
            mode = best_mode(formats) if role == 'scene' else eye_mode(formats)      # the scene camera: its largest picture; the eye camera: its fastest
            if not mode: raise ValueError(f'相机“{name}”没有 MJPEG 采集格式。')
            sources.append(FFmpegSource(self.ffmpeg, name, mode['size'], mode['fps']))
        if len({id(s) for s in sources}) != 2: raise ValueError('场景相机和眼相机是同一台设备。')
        return sources[0], sources[1], 'replay' if self.replay['scene'] or self.replay['eye'] else 'camera'

    def start_capture(self, body):
        if self.capture: return {'ok': False, 'error': '采集已经在运行。'}
        try:
            scene, eye, source = self.sources(body.get('scene'), body.get('eye'))
        except (ValueError, OSError) as error: return {'ok': False, 'error': str(error)}
        capture = Capture(self.detector)
        try:
            capture.start(scene, eye, synthetic=self.synthetic, source=source)
        except RuntimeError as error:
            return {'ok': False, 'error': str(error)}
        capture.notes = (f"sources: {source}; scene {_source_label(scene)}; eye {_source_label(eye)}",)
        with self.lock:
            self.capture = capture; self.checking = False; self.announced = None; self.rated = False
            self.calibration = live.LiveCalibration(self.schedule, capture.tracker, capture.watcher, self.root / 'outputs', self.root / 'recordings')
            if self.active_mapping: self._apply(self.active_mapping, quiet=True)
            if self.record: self._record_start()
        self.note('启动采集' + ('（合成画面）' if source == 'synthetic' else '（录像回放）' if source == 'replay' else
                                f'：场景相机 {body.get("scene")}，眼相机 {body.get("eye")}'))
        return {'ok': True}

    def stop_capture(self):
        """Stop everything, the recorder first, so that a recording that is on is written to its end before
        the frames stop coming. Stopping twice is all right. (Until 2026-12-16 this failed half-way when the
        record switch was on — the recorder was never stopped and the cameras stayed busy — because the
        recorder was asked for through ``self.capture`` after that had been cleared.)"""
        capture = self.capture
        if not capture: return {'ok': True}
        if self.calibration: self.calibration.cancel()
        if self.record: self._record_stop('停止采集', capture)
        self.capture = None
        capture.stop(); self.checking = False; self.synthetic = None
        self.note('停止采集')
        return {'ok': True}

    def set_check(self, on):
        """The page shows the plain slide with a ring in the centre (on) or has left (off)."""
        if not self.capture: return {'ok': False, 'error': '请先启动采集。'}
        self.checking = bool(on); self.capture.watcher.set_want(self.checking)
        if self.checking: self.capture.watcher.set_expect((.5, .5))
        if self.synthetic: self.synthetic.look(.5, .5) if on else self.synthetic.look(None)
        return {'ok': True}

    # ---------- screen calibration ----------
    def begin_calibration(self):
        if not self.capture or not self.capture.running: return {'ok': False, 'error': '请先启动采集。'}
        if self.calibration.state == 'running': return {'ok': False, 'error': '标定正在进行。'}
        if self.calibration.state == 'finishing': return {'ok': False, 'error': '上一次标定还在计算结果，请等几秒。'}
        self.checking = False                                  # the check picture gives way to the calibration targets
        token = self.calibration.begin()
        if self.synthetic: self.synthetic.look(.5, .5)
        self.note(f'开始屏幕标定（约 {round(self.schedule["duration_s"])} 秒）')
        return {'ok': True, 'token': token, 'schedule': {k: v for k, v in self.schedule.items() if k != 'by_id'}}

    def target_shown(self, body):
        calibration = self.calibration; target = str(body.get('target_id'))
        if calibration and calibration.state == 'running' and body.get('token') == calibration.token:
            calibration.target_shown(target)
            slide = self.schedule['by_id'].get(target)
            if self.synthetic and slide: self.synthetic.look(slide['x_norm'], slide['y_norm'])
        return {'ok': True}

    def finish_calibration(self, body):
        calibration = self.calibration
        if calibration and calibration.state == 'running' and body.get('token') == calibration.token and self.capture:
            calibration.finish(self.capture.snapshot()['scene_size'])
        return {'ok': True}

    def cancel_calibration(self, body):
        calibration = self.calibration
        ended = calibration and (not body.get('token') or body.get('token') == calibration.token) and \
            calibration.cancel(str(body.get('reason') or ''))
        if ended: self.note('屏幕标定已中止' + (f'：{body.get("reason")}' if body.get('reason') else ''))
        if self.synthetic and not self.checking and not (calibration and calibration.state == 'running'): self.synthetic.look(None)
        return {'ok': True}

    def load_mapping(self, body):
        """Use a saved calibration instead of a new one: one of ``outputs/live-*``, or any folder with a mapping.json."""
        if not self.capture or not self.capture.running: return {'ok': False, 'error': '请先启动采集，再载入标定。'}
        if self.calibration.state == 'finishing': return {'ok': False, 'error': '标定还在计算结果，请等几秒再载入。'}
        folder = str(body.get('folder') or '').strip()
        path = self.root / 'outputs' / folder / 'mapping.json' if folder else Path(str(body.get('path') or '').strip().strip('"'))
        if not path.is_absolute(): path = self.root / path
        try: model, hull, summary = live.load_mapping(path)
        except (OSError, ValueError) as error: return {'ok': False, 'error': f'载入失败：{error}'}
        size = self.capture.snapshot()['scene_size']
        if size and [float(v) for v in model['output_scale']] != [float(v) for v in size]:
            return {'ok': False, 'error': f'这份标定是给 {int(model["output_scale"][0])}×{int(model["output_scale"][1])} 场景画面的，现在的场景画面是 {size[0]}×{size[1]}，不能用。'}
        self._apply(path.parent)
        return {'ok': True, 'message': f'已载入 {path.parent.name} 里的标定。眼镜挪动过的话请重新标定。'}

    def _apply(self, folder, quiet=False):
        """Put a saved mapping to work and show it as the current calibration."""
        try: model, hull, summary = live.load_mapping(Path(folder) / 'mapping.json')
        except (OSError, ValueError) as error:
            self.note(f'没有载入上次的标定：{error}'); return
        self.capture.tracker.set_mapping(model, hull)
        self.calibration.adopt(summary or _plain_summary(model, folder), model)
        self.active_mapping = Path(folder)
        if not quiet: self.note(f'已载入标定 {Path(folder).name}')

    # ---------- the record switch and the bubble settings ----------
    def _record_start(self):
        base = f'Live-dual-{time.strftime("%Y%m%d-%H%M%S")}'
        folder, number = self.root / 'recordings' / base, 2
        while folder.exists(): folder = self.root / 'recordings' / f'{base}-{number}'; number += 1      # started twice within a second
        self.capture.set_record(True, folder); self.recording = folder
        self.note(f'开始录像：recordings\\{folder.name}')

    def _record_stop(self, reason, capture=None):
        """End the recording that ``capture`` is making (the one running now when none is given)."""
        capture = self.capture if capture is None else capture
        summary = capture.set_record(False) if capture else None
        if summary: self.note(f'{reason}，录像写完：recordings\\{Path(summary["folder"]).name}（眼相机 {summary["eye"]["frames"]} 帧，场景相机 {summary["scene"]["frames"]} 帧）')
        self.recording = None

    def set_settings(self, body):
        message = None
        with self.lock:
            for key in DEFAULT_SETTINGS:
                if key in body: self.settings[key] = bool(body[key]) if isinstance(DEFAULT_SETTINGS[key], bool) else float(body[key])
        if 'record' in body and bool(body['record']) != self.record:
            self.record = bool(body['record'])
            if not self.record:
                if self.capture: self._record_stop('关掉了录像开关')
                message = '录像已关闭。'
            elif self.capture and self.capture.running: self._record_start(); message = '开始录像。停止采集或关掉开关时，录像文件写完。'
            else: message = '录像开关已打开，启动采集时开始录像。'
            self.note('打开“同时录像”' if self.record else '关闭“同时录像”')
        return {'ok': True, 'message': message}

    # ---------- what the page reads ----------
    def snapshot(self):
        capture = self.capture
        calibration = self.calibration.snapshot() if self.calibration else {'state': 'idle', 'progress': None, 'result': None, 'message': None, 'folder': None}
        screen = None
        if capture and capture.watcher and capture.watcher.latest:
            latest = capture.watcher.latest; screen = {k: latest[k] for k in ('found', 'markers', 'target_score', 'fraction')}
        with self.lock: log = list(self.log)
        return {'capture': capture.snapshot() if capture else {'running': False, 'scene_fps': 0., 'eye_fps': 0., 'eye_detected_fps': 0., 'scene_size': None, 'eye_size': None, 'error': None, 'source': None},
                'source_mode': 'synthetic' if self.synthetic_on else 'replay' if self.replay['scene'] or self.replay['eye'] else 'camera',
                'screen': screen, 'calibration': calibration, 'record': self.record, 'recording': self.recording.name if self.recording else None,
                'settings': self.settings, 'log': log[::-1][:14], 'active_mapping': self.active_mapping.name if self.active_mapping else None,
                'offline': self.offline.snapshot()}

    def monitor(self):
        """Four times a second: a camera that died, a calibration whose page went quiet or that just finished."""
        while self.monitoring:
            time.sleep(.25)
            try: self._watch()
            except Exception as error: self.note(f'后台检查出错：{type(error).__name__}: {error}')

    def _watch(self):
        capture = self.capture
        if not capture: return
        state = capture.snapshot()
        if state['error'] and not capture.running:
            self.note(f'采集中断：{state["error"]}'); self.stop_capture(); return
        if capture.running: self.calibration.watchdog(state['scene_size'])
        if capture.running and not self.rated and time.time() - capture.started > RATE_CHECK_S:
            self.rated = True                                     # said once per capture: a camera far slower than its format
            for source, role in ((capture.scene, '场景相机'), (capture.eye, '眼相机')):
                promised = getattr(source, 'fps', None)
                if not promised: continue                          # pictures made to a plan, or a recording played back
                given = source.rate()
                if given < SLOW_SHARE * promised:
                    self.note(f'{role}“{source.name}”按 {"×".join(str(int(v)) for v in source.size)} @ {promised:g} 帧/秒打开，实际只送来约 {given:.0f} 帧/秒。'
                              '常见原因：光线太暗，相机自动把曝光拉长了；或者 USB 口、集线器太慢，把相机直接接在电脑上再试。')
        seen = None                                             # what the check picture found: noted when it changes
        latest = capture.watcher.latest if self.checking and capture.watcher else None
        if latest: seen = (bool(latest['found']), latest['markers'])
        if seen != self.seen:
            self.seen = seen
            if seen: self.note(f'检查屏幕：屏幕已识别，四角标记 {seen[1]}/4' if seen[0] else '检查屏幕：没有识别到屏幕。显示器要完整出现在场景画面里，可以调高它的亮度。')
        calibration = self.calibration
        if calibration.state == 'done' and calibration.folder and calibration.folder != self.announced:
            self.announced = calibration.folder; self.active_mapping = calibration.folder
            held = (calibration.result.get('held_out') or {}).get('median_px')
            self.note(f'屏幕标定完成：独立检验点偏差中位数 {held:.1f} 像素' if held is not None else '屏幕标定完成，这次没有可用的独立检验点')
            self.note(f'标定结果保存在 outputs\\{calibration.folder.name}')
            if calibration.afterwards:
                self.note(f'这次有 {calibration.afterwards} 帧眼相机画面是标定结束后补检的：实时检测没跟上，标定不受影响，预览的气泡可能不够跟手')
            if self.recording and self.recording.is_dir():
                shutil.copy(calibration.folder / 'live_calibration.json', self.recording / 'live_calibration.json')
                self.note('这次标定的目标顺序和时间也存进了录像文件夹（live_calibration.json）')


def _plain_summary(model, folder):
    """What to show for a saved mapping that has no accuracy summary of its own."""
    empty = {'samples': 0}
    summary = {'fit_points': len(model.get('fit_target_ids', [])), 'model_kind': model.get('kind'), 'excluded_unstable_fit_targets': [], 'in_sample': empty,
               'cross_validated': empty, 'cross_validated_by_target': {}, 'held_out': empty, 'coverage': [0., 0.], 'rows': [], 'unseen_targets': 0,
               'source': f'{Path(folder).name}：没有随附的准确度报告'}
    path = Path(folder) / 'target_evaluation.json'
    try:
        evaluations = json.loads(path.read_text(encoding='utf8')); correspondence = json.loads((Path(folder) / 'correspondences.json').read_text(encoding='utf8'))
        if isinstance(correspondence, list) and all('center_error_px' in e for e in evaluations):
            from ..calibration import accuracy_summary
            summary.update(accuracy_summary(correspondence, evaluations, model))
    except (OSError, ValueError): pass
    return summary

class _Limited:
    """Only the bytes a request body announced, read from the connection."""

    def __init__(self, stream, length):
        self.stream, self.remaining = stream, max(0, int(length))

    def read(self, size=-1):
        size = self.remaining if size is None or size < 0 else min(size, self.remaining)
        data = self.stream.read(size) if size > 0 else b''
        self.remaining -= len(data); return data


def make_handler(studio):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args): pass

        def _send(self, status, body, content_type='application/json; charset=utf-8'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _file(self, path):
            path = Path(path)
            if not path.is_file(): return self._send(404, {'ok': False, 'error': 'not found'})
            self._send(200, path.read_bytes(), MIME.get(path.suffix, 'application/octet-stream'))

        def _download(self, path, name):
            """A file for the browser to save under ``name``. The name goes into the header twice: an ASCII one
            for programs that cannot read anything else, and the real one."""
            data = path.read_bytes()
            stem = Path(name).stem
            for word, english in ASCII_FALLBACK.items():              # 眼动数据-… → eye-movement-data-…
                if stem.startswith(word): stem = english + stem[len(word):]
            plain = re.sub(r'[^A-Za-z0-9._-]', '-', stem) + path.suffix   # whatever is not ASCII yet becomes a dash
            self.send_response(200)
            self.send_header('Content-Type', MIME.get(path.suffix, 'application/octet-stream'))
            self.send_header('Content-Disposition', f'attachment; filename="{plain}"; filename*=UTF-8\'\'{quote(name)}')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _video_file(self, path):
            """A video as a whole or, with a Range header, as the part the browser asks for (it seeks that way)."""
            size = path.stat().st_size; start, end = 0, size - 1
            asked = re.match(r'bytes=(\d*)-(\d*)$', self.headers.get('Range') or '')
            if asked:
                if asked[1]: start = int(asked[1]); end = int(asked[2]) if asked[2] else size - 1
                elif asked[2]: start = max(0, size - int(asked[2]))
                end = min(end, size - 1)
                if start > end or start >= size: return self._send(416, b'', 'text/plain')
            length = end - start + 1
            self.send_response(206 if asked else 200)
            self.send_header('Content-Type', MIME['.mp4']); self.send_header('Accept-Ranges', 'bytes'); self.send_header('Content-Length', str(length))
            if asked: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Cache-Control', 'no-store'); self.end_headers()
            with path.open('rb') as source:
                source.seek(start); remaining = length
                while remaining > 0:
                    chunk = source.read(min(1 << 20, remaining))
                    if not chunk: break
                    self.wfile.write(chunk); remaining -= len(chunk)
            self.close_connection = True

        def _stream(self, content_type):
            """Headers of an endless response; the client reads until the connection closes."""
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True

        def _video(self, hub):
            self._stream('multipart/x-mixed-replace; boundary=frame')
            q = hub.subscribe()
            try:
                while True:
                    try: frame = q.get(timeout=1)
                    except queue.Empty: continue
                    # the page compares this stamp with its own clock, read from /api/ping: wall-clock milliseconds
                    head = f'--frame\r\nContent-Type: image/jpeg\r\nX-Frame-Time: {frame.t_us // 1000}\r\nContent-Length: {len(frame.data)}\r\n\r\n'.encode('ascii')
                    self.wfile.write(head + frame.data + b'\r\n'); self.wfile.flush()
            finally: hub.unsubscribe(q)

        def _events(self):
            self._stream('text/event-stream')
            last = None
            while True:
                snap = json.dumps(studio.snapshot(), ensure_ascii=False)
                if snap != last:
                    self.wfile.write(f'event: status\ndata: {snap}\n\n'.encode('utf8')); self.wfile.flush(); last = snap
                time.sleep(.25)

        def _gaze(self):
            """The gaze samples as they are mapped: one event a batch, in the form the page's tracker takes."""
            capture = studio.capture
            if not capture: return self._send(404, {'ok': False, 'error': 'capture is not running'})
            self._stream('text/event-stream')
            q = capture.gaze.subscribe()
            try:
                while studio.capture is capture:                  # ends by itself once this capture has been stopped
                    try: batch = q.get(timeout=2)
                    except queue.Empty:
                        self.wfile.write(b': ping\n\n'); self.wfile.flush(); continue
                    data = json.dumps(batch, separators=(',', ':'))
                    self.wfile.write(f'event: gaze\ndata: {data}\n\n'.encode('utf8')); self.wfile.flush()
            finally: capture.gaze.unsubscribe(q)

        def _hub(self, name):
            """The frames of a picture stream (``scene`` or ``eye``); None while no capture runs."""
            capture = studio.capture
            if not capture: return None
            if name == 'scene': return capture.synthetic.scene.frames if capture.synthetic else capture.scene.frames
            return capture.thumb if name == 'eye' else None

        def do_GET(self):
            url = urlparse(self.path); path = url.path
            try:
                if path in ('/', '/index.html'): return self._file(WEB / 'index.html')
                if path == '/favicon.ico': return self._send(204, b'', 'image/x-icon')
                if path.startswith('/api/status'): return self._send(200, studio.snapshot())
                if path == '/api/events': return self._events()
                if path == '/stream/gaze': return self._gaze()
                if path.startswith('/stream/'):
                    hub = self._hub(path[8:])
                    return self._video(hub) if hub else self._send(404, {'ok': False, 'error': 'capture is not running'})
                if path == '/api/live/calibrations': return self._send(200, live.saved_calibrations(studio.root / 'outputs'))
                if path == '/api/offline/dashboard':
                    path_metrics = studio.offline.output / 'metrics' / 'dashboard.json' if studio.offline.output else None
                    if not path_metrics or not path_metrics.is_file(): return self._send(404, {'ok': False, 'error': '还没有眼动指标。先在“离线处理”里分析一段录像。'})
                    return self._file(path_metrics)
                if path == '/api/offline/export':                  # the Excel workbook of the analysis, as a download
                    try: file, name = studio.offline.excel()
                    except JOB_ERRORS as error: return self._send(404, {'ok': False, 'error': str(error)})
                    return self._download(file, name)
                if path.startswith('/api/offline/video/'):
                    files = studio.offline.paths(unquote(path[len('/api/offline/video/'):]))
                    if not files: return self._send(404, {'ok': False, 'error': 'not found'})
                    return self._video_file(files[1] if files[1].is_file() else files[0]) if files[0] else self._send(404, {'ok': False, 'error': 'not rendered'})
                if path.startswith('/api/offline/still/'):
                    files = studio.offline.paths(unquote(path[len('/api/offline/still/'):]))
                    return self._file(files[2]) if files and files[2] else self._send(404, {'ok': False, 'error': 'not rendered'})
                if path.startswith('/') and '/' not in path[1:] and (WEB / path[1:]).is_file(): return self._file(WEB / path[1:])
                return self._send(404, {'ok': False, 'error': 'not found'})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def do_POST(self):
            url = urlparse(self.path); path = url.path
            body = {}
            try:
                if path == '/api/offline/upload':
                    name = parse_qs(url.query).get('name', ['recording.zip'])[0]
                    length = int(self.headers.get('Content-Length') or 0)
                    result = studio.offline.open(name=unquote(name), stream=_Limited(self.rfile, length)) or {'ok': True}
                else:
                    length = int(self.headers.get('Content-Length') or 0)
                    raw = self.rfile.read(length) if length else b''
                    try: body = json.loads(raw.decode('utf8')) if raw else {}
                    except ValueError: body = {}
                    if not isinstance(body, dict): body = {}
                    result = self._post(path, body)
                return self._send(200, result)
            except JOB_ERRORS as error:
                self.close_connection = True                  # the body may not have been read to its end
                return self._send(200, {'ok': False, 'error': str(error)})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def _post(self, path, body):
            if path == '/api/ping': return {'t': time.time() * 1000}
            if path == '/api/cameras/check': return studio.check_cameras()
            if path == '/api/live/start': return studio.start_capture(body)
            if path == '/api/live/stop': return studio.stop_capture()
            if path == '/api/live/check': return studio.set_check(body.get('on', True))
            if path == '/api/live/calibrate': return studio.begin_calibration()
            if path == '/api/live/shown': return studio.target_shown(body)
            if path == '/api/live/calibration/done': return studio.finish_calibration(body)
            if path == '/api/live/calibration/cancel': return studio.cancel_calibration(body)
            if path == '/api/live/load_mapping': return studio.load_mapping(body)
            if path == '/api/live/settings': return studio.set_settings(body)
            if path == '/api/offline/open': studio.offline.open(folder=str(body.get('path') or '')); return {'ok': True}
            if path == '/api/offline/analyze': studio.offline.analyze(body.get('options')); return {'ok': True}
            if path == '/api/offline/answer': studio.offline.answer(body.get('value')); return {'ok': True}
            if path == '/api/offline/render':
                studio.offline.render(body.get('start'), body.get('end'), body.get('validation') is not False,
                                      body.get('objects_video') is not False)
                return {'ok': True}
            if path == '/api/offline/open-validation':
                if self.headers.get('Sec-Fetch-Site') not in (None, 'same-origin'):
                    raise ValueError('请从当前控制台打开视频。')
                studio.offline.open_validation()
                return {'ok': True}
            if path == '/api/offline/recalc':
                return studio.offline.recalculate(body.get('start'), body.get('end'))
            if path == '/api/offline/open-dashboard':
                if self.headers.get('Sec-Fetch-Site') not in (None, 'same-origin'):
                    raise ValueError('请从当前控制台打开数据大屏。')
                studio.offline.open_dashboard()
                return {'ok': True}
            if path == '/api/offline/cancel': studio.offline.cancel(); return {'ok': True}
            return {'ok': False, 'error': 'not found'}

    return Handler


class V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6          # so that “localhost” works whether it resolves to ::1 or 127.0.0.1
    daemon_threads = True


def free_port(first):
    """The first free port from ``first`` on. Windows lets a second process bind a port that is in use, so ask by connecting."""
    for port in range(first, first + 20):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=.4): continue
        except OSError: return port
    raise SystemExit(f'{first} 到 {first + 19} 端口都被占用了。')


def main():
    parser = argparse.ArgumentParser(description='穿戴式眼动控制台：离线出片与现场实时预览。')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='do not open the browser')
    parser.add_argument('--ffmpeg', help='ffmpeg.exe to read the cameras with (default: the copy that comes with the program)')
    parser.add_argument('--synthetic', action='store_true', help='live part on pictures made to a known plan, for trying it without cameras')
    parser.add_argument('--replay-scene', help='play this recording folder (under the project root) as the scene camera')
    parser.add_argument('--replay-eye', help='play this recording folder (under the project root) as the eye camera')
    args = parser.parse_args()
    try:
        import ctypes; ctypes.windll.winmm.timeBeginPeriod(1)   # 1 ms sleep resolution, for even pacing on Windows
    except Exception: pass
    try: ffmpeg = ffmpeg_path(args.ffmpeg)
    except FileNotFoundError as error:
        ffmpeg = None; print(f'{error} 相机采集和视频转码用不了，离线处理不受影响。', flush=True)
    studio = Studio(Path(__file__).resolve().parents[3], ffmpeg, args.synthetic, args.replay_scene, args.replay_eye)
    threading.Thread(target=studio.monitor, daemon=True).start()
    handler = make_handler(studio)
    server = ThreadingHTTPServer(('127.0.0.1', free_port(args.port)), handler); server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        v6 = V6Server(('::1', server.server_address[1]), handler); threading.Thread(target=v6.serve_forever, daemon=True).start()
    except OSError: pass
    url = f'http://127.0.0.1:{server.server_address[1]}/'
    if server.server_address[1] != args.port: print(f'端口 {args.port} 已被占用（可能已经开着一个窗口），这次用的是 {server.server_address[1]}。', flush=True)
    print(f'控制台已启动：{url}\n在浏览器里完成全部操作。关闭这个窗口（或按 Ctrl+C）即结束。', flush=True)
    if not args.no_browser: webbrowser.open(url)
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt: pass
    finally:
        studio.stop_capture(); server.shutdown(); server.server_close()


if __name__ == '__main__':
    main()
