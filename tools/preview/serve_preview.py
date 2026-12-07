"""前端预览服务：用一段已有录像回放，冒充两路相机的实时画面。

目的只是让控制台和显示页面能打开、能操作，看清功能和流程。它不是正式后端：
相机列表是示例，标定结果是一次真实幻灯片标定的报告；场景画面、眼相机画面和
注视数据来自录像回放。除示例结果里的留一交叉验证借用项目已有的拟合函数外，只用标准库。

用法（在项目根目录，或双击“前端预览.bat”）：
    .venv\\Scripts\\python.exe tools\\preview\\serve_preview.py
启动后自动打开 http://127.0.0.1:8765/ （同一页里完成全部操作，屏幕标定和全屏预览占满整个屏幕）
"""
from __future__ import annotations
import argparse
import csv
import json
import queue
import socket
import statistics
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / 'src' / 'eyetrack' / 'web'
RECORDING_NAME = 'UVC-dual-1796533539296'
RECORDING = ROOT / RECORDING_NAME
GAZE = ROOT / 'outputs' / 'presentation-1796533539296' / 'gaze_samples.csv'
STILLS = ROOT / 'outputs' / 'presentation-1796533539296'
EYE_SAMPLES = ROOT / 'outputs' / 'session-1796533539296-eye3d' / 'samples.csv'
EXAMPLE_NAME = '1796441282847'
EXAMPLE = ROOT / 'outputs' / f'session-{EXAMPLE_NAME}-mapped-stable'   # 示例标定结果：这次幻灯片标定的报告
FIRST_SCENE_FRAME, LAST_SCENE_FRAME = 1142, 1823                      # 与 03 号预览视频相同的任务段
SCENE_SIZE, EYE_SIZE = [1920, 1080], [320, 240]
EYE_EVERY = 4                                                         # 眼相机缩略图每 4 帧取 1 帧，约 30 帧/秒
WATCHDOG_S = 3.                                                       # 显示页面这么久还没上报目标，就当作它没响应
DRAWN = ('mapped_in_support', 'extrapolated')
CAMERAS = [   # 示例设备：型号与采集格式抄自《智能眼镜双摄参数与实测数据汇总》
    {'name': 'HBVCAM Camera', 'role': 'scene', 'usb': '0BDA:0567',
     'modes': ['1920×1080  MJPG  30 帧/秒', '1920×1080  YUY2  5', '1280×720  MJPG  30', '640×480  MJPG  30', '320×240  MJPG  30']},
    {'name': 'USB Camera', 'role': 'eye', 'usb': '0C45:6366',
     'modes': ['320×240  MJPG  120 帧/秒', '320×240  YUY2  30', '640×480  MJPG  30', '160×120  MJPG  30']},
]
STILL_FILES = {'pupil': 'preview_pupil_12s.jpg', 'model': 'preview_model_12s.jpg', 'gaze': 'preview_gaze_04s.jpg'}
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
        '.jpg': 'image/jpeg', '.png': 'image/png'}


def schedule(hold_s=1.2, gap_s=.3, prepare_s=2.):
    """Targets in the order and pace of the live screen calibration (9 fit, 4 held-out; about 22 s in total)."""
    grid = [.15, .5, .85]
    slides = [dict(slide=1, kind='target', phase='准备', target_id='准备', x_norm=.5, y_norm=.5, duration_s=prepare_s, gap_s=0., role='prepare_not_fit')]
    for key in ('5', '1', '3', '7', '9', '2', '8', '4', '6'):
        k = int(key) - 1
        slides.append(dict(slide=len(slides) + 1, kind='target', phase='标定', target_id='C' + key, x_norm=grid[k % 3], y_norm=grid[k // 3],
                           duration_s=hold_s, gap_s=gap_s, role='fit'))
    for n, (x, y) in enumerate([(.325, .325), (.675, .325), (.675, .675), (.325, .675)]):
        slides.append(dict(slide=len(slides) + 1, kind='target', phase='独立检验', target_id=f'V{n + 1}', x_norm=x, y_norm=y,
                           duration_s=hold_s, gap_s=gap_s, role='validation_unseen'))
    return {'slides': slides, 'duration_s': round(sum(s['duration_s'] + s['gap_s'] for s in slides), 1)}


SCHEDULE = schedule()


class Hub:
    """One-to-many hand-over. Every subscriber has a short queue; a subscriber that falls behind loses its oldest item."""

    def __init__(self, capacity):
        self.lock = threading.Lock(); self.subs = []; self.capacity = capacity

    def subscribe(self):
        q = queue.Queue(maxsize=self.capacity)
        with self.lock: self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs: self.subs.remove(q)

    def count(self):
        with self.lock: return len(self.subs)

    def publish(self, item):
        with self.lock: subs = list(self.subs)
        for q in subs:
            try: q.put_nowait(item)
            except queue.Full:
                try: q.get_nowait()
                except queue.Empty: pass
                try: q.put_nowait(item)
                except queue.Full: pass


class Replay:
    """Plays the task part of a recording back at its own pace, as the two cameras would deliver it."""

    def __init__(self):
        self.lock = threading.Lock(); self.running = False; self.started = 0.
        self.scene = Hub(3); self.eye = Hub(3); self.gaze = Hub(200)
        self.marks = {'scene': [], 'eye': []}
        self._load()

    def _load(self):
        with (RECORDING / 'environment-frames.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = [r for r in csv.DictReader(f) if FIRST_SCENE_FRAME <= int(r['frame']) <= LAST_SCENE_FRAME]
        self.scenes = [(int(r['offset_bytes']), int(r['size_bytes']), int(r['host_batch_us'])) for r in rows]
        first, last = self.scenes[0][2], self.scenes[-1][2]
        with EYE_SAMPLES.open(encoding='utf-8-sig', newline='') as f:
            eye = {int(r['frame']): r for r in csv.DictReader(f)}
            self.eyes = [(int(r['offset_bytes']), int(r['size_bytes']), int(r['host_batch_us']))
                         for r in eye.values() if first <= int(r['host_batch_us']) <= last][::EYE_EVERY]
        self.gazes = []
        with GAZE.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                t = int(r['host_batch_us'])
                if not first <= t <= last: continue
                sample = {'t': t, 's': r['mapping_status']}
                if r['mapping_status'] in DRAWN:
                    sample['x'] = float(r['x_scene_px']); sample['y'] = float(r['y_scene_px'])
                e = eye.get(int(r['eye_frame']))
                if e and e['status_2d'] == 'valid':
                    sample['e'] = [float(e[k]) for k in ('pupil_x_px', 'pupil_y_px', 'ellipse_axis0_px', 'ellipse_axis1_px', 'ellipse_angle_deg')]
                self.gazes.append(sample)

    def start(self):
        with self.lock:
            if self.running: return False
            self.running = True; self.started = time.perf_counter()
        for target in (self._scene_loop, self._eye_loop): threading.Thread(target=target, daemon=True).start()
        return True

    def stop(self):
        with self.lock: self.running = False

    def active(self):
        with self.lock: return self.running

    def rate(self, stream):
        now = time.perf_counter()
        self.marks[stream] = [t for t in self.marks[stream] if now - t < 2.]
        return len(self.marks[stream]) / 2.

    def _scene_loop(self):
        gazes = self.gazes; state = {'next': 0}

        def deliver(index, host, data):
            self.scene.publish((time.time() * 1000, data)); self.marks['scene'].append(time.perf_counter())
            batch = []
            while state['next'] < len(gazes) and gazes[state['next']]['t'] <= host:
                batch.append(gazes[state['next']]); state['next'] += 1
            if batch: self.gaze.publish(batch)

        self._loop(self.scenes, 'environment.mjpeg', deliver, lambda: state.update(next=0))

    def _eye_loop(self):
        def deliver(index, host, data):
            self.eye.publish((time.time() * 1000, data)); self.marks['eye'].append(time.perf_counter())
        self._loop(self.eyes, 'eye.mjpeg', deliver, lambda: None)

    def _loop(self, items, video, deliver, reset):
        """Publish every item when its moment in the recording comes round; both loops share one clock."""
        first = self.scenes[0][2]; span = (self.scenes[-1][2] - first) / 1e6
        index = 0; previous = -1.
        with (RECORDING / video).open('rb') as stream:
            while self.running:
                position = (time.perf_counter() - self.started) % span
                if position < previous: index = 0; reset()          # the recording starts over
                previous = position
                if index >= len(items): time.sleep(.002); continue
                wait = (items[index][2] - first) / 1e6 - position
                if wait > .0012: time.sleep(wait - .001); continue  # not due yet
                if wait < -.25: index += 1; continue                # far behind after a stall: let that frame go
                offset, size, host = items[index]
                stream.seek(offset); deliver(index, host, stream.read(size))
                index += 1


def _stats(values):
    values = [v for v in values if v is not None]
    if not values: return {'n': 0}
    return {'n': len(values), 'median_px': round(statistics.median(values), 1), 'max_px': round(max(values), 1)}


def _cross_validated(correspondence, model):
    """Leave-one-out error at every fitted point, refitting the same kind of model without it."""
    try:
        import numpy as np
        from eyetrack.mapping import fit_model, predict
    except Exception: return {}
    try:
        rows = [r for r in correspondence if r['target_id'] in model['fit_target_ids']]
        x = np.array([r['eye_median'] for r in rows], float)
        target = np.array([r['target_scene_median'] for r in rows], float)
        scale = np.array(model['output_scale'], float); out = {}
        for i, r in enumerate(rows):
            keep = [j for j in range(len(rows)) if j != i]
            refit = fit_model(x[keep], target[keep] / scale, model['kind'], model['ridge'])
            out[r['target_id']] = float(np.linalg.norm(predict(refit, [x[i]])[0] * scale - target[i]))
    except Exception: return {}
    return {k: round(v, 1) for k, v in out.items()}


def example_result():
    """The accuracy figures of an earlier slide calibration, laid out the way the live report will be."""
    folder = EXAMPLE
    report = json.loads((folder / 'report.json').read_text(encoding='utf8'))
    evaluation = json.loads((folder / 'target_evaluation.json').read_text(encoding='utf8'))
    correspondence = json.loads((folder / 'correspondences.json').read_text(encoding='utf8'))
    model = json.loads((folder / 'mapping.json').read_text(encoding='utf8'))
    rows = [{'target_id': e['target_id'], 'role': e['role'], 'used_for_fit': bool(e['used_for_fit']), 'center_error_px': round(e['center_error_px'], 1)}
            for e in evaluation if e['role'] in ('fit', 'validation_unseen')]
    loo = _cross_validated(correspondence, model)
    used = [r for r in rows if r['used_for_fit']]
    held = [r for r in rows if r['role'] == 'validation_unseen']
    points = [r['target_scene_median'] for r in correspondence if r['target_id'] in model['fit_target_ids']]
    width, height = model['output_scale']
    return {'source': f'示例数字：取自录像 {EXAMPLE_NAME} 的幻灯片标定报告', 'model_kind': model['kind'], 'fit_points': len(used),
            'in_sample': _stats([r['center_error_px'] for r in used]),
            'cross_validated': _stats([loo.get(r['target_id']) for r in used]),
            'held_out': _stats([r['center_error_px'] for r in held]),
            'coverage': [round((max(p[0] for p in points) - min(p[0] for p in points)) / width, 3),
                        round((max(p[1] for p in points) - min(p[1] for p in points)) / height, 3)],
            'rows': rows, 'cross_validated_by_target': loo}


class Preview:
    """Everything the page reads or changes: capture state, calibration progress, switches."""

    def __init__(self):
        self.lock = threading.Lock(); self.replay = Replay()
        self.record = False
        self.settings = {'radius': 72., 'follow_speed': 12., 'trail_ms': 200., 'glow': 32., 'wobble': 6., 'eye_inset': False, 'readouts': False}
        self.calibration = {'state': 'idle', 'token': None, 'started_ms': None, 'shown': [], 'result': None, 'message': None}
        self.log = []

    def note(self, text):
        with self.lock: self.log.append(f'{time.strftime("%H:%M:%S")}  {text}'); del self.log[:-30]

    def begin_calibration(self):
        """Start a calibration. The page shows the targets full-screen and reports each one as it appears."""
        if not self.replay.active(): return None, '请先启动采集'
        token = f'{int(time.time() * 1000):x}'
        with self.lock:
            self.calibration = {'state': 'running', 'token': token, 'started_ms': time.time() * 1000, 'shown': [], 'result': None, 'message': None}
        self.note(f'开始屏幕标定（约 {SCHEDULE["duration_s"]:g} 秒）')
        return token, None

    def shown(self, body):
        with self.lock:
            if self.calibration['state'] == 'running' and body.get('token') == self.calibration['token']:
                self.calibration['shown'].append({'target_id': body.get('target_id'), 'at_ms': time.time() * 1000})

    def finish_calibration(self, body):
        with self.lock:
            if self.calibration['state'] != 'running' or body.get('token') != self.calibration['token']: return
            self.calibration.update(state='done', result=example_result())
        self.note('屏幕标定完成')

    def fail_calibration(self, message):
        with self.lock:
            if self.calibration['state'] != 'running': return
            self.calibration.update(state='failed', message=message)
        self.note(f'屏幕标定中止：{message}')

    def cancel_calibration(self, body):
        with self.lock:
            if self.calibration['state'] == 'running' and body.get('token') == self.calibration['token']:
                self.calibration.update(state='idle', message=None)
        self.note('屏幕标定已取消：' + str(body.get('reason') or ''))

    def snapshot(self):
        c = self.calibration; now = time.time() * 1000; progress = None
        if c['state'] == 'running':
            elapsed = (now - c['started_ms']) / 1000
            # The display page reports every target as it appears. Silence longer than one target and its gap means it stopped.
            shown = min(len(c['shown']), len(SCHEDULE['slides']) - 1)
            silence = (now - c['shown'][-1]['at_ms']) / 1000 if c['shown'] else elapsed
            allowed = WATCHDOG_S if not c['shown'] else SCHEDULE['slides'][shown - 1]['duration_s'] + SCHEDULE['slides'][shown - 1]['gap_s'] + 2.5
            if silence > allowed or elapsed > SCHEDULE['duration_s'] + 5:
                self.fail_calibration('显示页面没有响应：窗口可能被最小化或切到了后台')
        if c['state'] == 'running':
            shown = min(len(c['shown']), len(SCHEDULE['slides']))
            progress = {'shown': shown, 'total': len(SCHEDULE['slides']),
                        'current': SCHEDULE['slides'][shown - 1]['target_id'] if shown else '准备',
                        'elapsed_s': round(elapsed, 1), 'total_s': SCHEDULE['duration_s']}
        return {'preview': {'recording': RECORDING_NAME, 'note': '前端预览：画面和注视数据来自录像回放；相机列表和标定结果是示例'},
                'capture': {'running': self.replay.active(), 'scene_fps': round(self.replay.rate('scene'), 1),
                            'eye_fps': round(self.replay.rate('eye'), 1) * EYE_EVERY, 'scene_size': SCENE_SIZE, 'eye_size': EYE_SIZE},
                'screen': {'found': True, 'markers': 4, 'target_score': .82, 'fraction': [.41, .38]} if self.replay.active() else None,
                'calibration': {'state': c['state'], 'progress': progress, 'result': c['result'], 'message': c['message']},
                'record': self.record, 'settings': self.settings, 'log': self.log[-14:]}


def make_handler(preview):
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
            path = path.resolve()
            if not path.is_file(): return self._send(404, {'error': 'not found'})
            self._send(200, path.read_bytes(), MIME.get(path.suffix, 'application/octet-stream'))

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
                    try: stamp, jpeg = q.get(timeout=1)
                    except queue.Empty: continue
                    head = f'--frame\r\nContent-Type: image/jpeg\r\nX-Frame-Time: {int(stamp)}\r\nContent-Length: {len(jpeg)}\r\n\r\n'.encode('ascii')
                    self.wfile.write(head + jpeg + b'\r\n'); self.wfile.flush()
            finally: hub.unsubscribe(q)

        def _events(self):
            self._stream('text/event-stream')
            last = None
            while True:
                snap = json.dumps(preview.snapshot(), ensure_ascii=False)
                if snap != last:
                    self.wfile.write(f'event: status\ndata: {snap}\n\n'.encode('utf8')); self.wfile.flush(); last = snap
                time.sleep(.25)

        def _gaze(self):
            self._stream('text/event-stream')
            q = preview.replay.gaze.subscribe()
            try:
                while True:
                    try: batch = q.get(timeout=5)
                    except queue.Empty:
                        self.wfile.write(b': ping\n\n'); self.wfile.flush(); continue
                    data = json.dumps(batch, separators=(',', ':'))
                    self.wfile.write(f'event: gaze\ndata: {data}\n\n'.encode('utf8')); self.wfile.flush()
            finally: preview.replay.gaze.unsubscribe(q)

        def do_GET(self):
            url = urlparse(self.path); path = url.path
            try:
                if path in ('/', '/index.html'): return self._file(WEB / 'index.html')
                if path.startswith('/api/status'): return self._send(200, preview.snapshot())
                if path == '/api/events': return self._events()
                if path == '/stream/scene': return self._video(preview.replay.scene)
                if path == '/stream/eye': return self._video(preview.replay.eye)
                if path == '/stream/gaze': return self._gaze()
                if path.startswith('/example/still'):
                    key = parse_qs(url.query).get('name', [''])[0]
                    if key in STILL_FILES and (STILLS / STILL_FILES[key]).is_file(): return self._file(STILLS / STILL_FILES[key])
                if path.startswith('/') and '/' not in path[1:]: return self._file(WEB / path[1:])
                return self._send(404, {'error': 'not found'})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(length) if length else b''
            try: body = json.loads(raw.decode('utf8')) if raw else {}
            except ValueError: body = {}
            try:
                return self._post(path, body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def _post(self, path, body):
            if path == '/api/ping': return self._send(200, {'t': time.time() * 1000})
            if path == '/api/cameras/check':
                preview.note('检查相机（示例设备列表）'); return self._send(200, {'ok': True, 'cameras': CAMERAS})
            if path == '/api/live/start':
                preview.replay.start(); preview.note(f'启动采集：回放录像 {RECORDING_NAME} 的任务段'); return self._send(200, {'ok': True})
            if path == '/api/live/stop':
                preview.cancel_calibration({'token': preview.calibration['token']}); preview.replay.stop(); preview.note('停止采集')
                return self._send(200, {'ok': True})
            if path == '/api/live/calibrate':
                token, error = preview.begin_calibration()
                return self._send(200, {'ok': not error, 'error': error, 'token': token, 'schedule': SCHEDULE})
            if path == '/api/live/shown':
                preview.shown(body); return self._send(200, {'ok': True})
            if path == '/api/live/calibration/done':
                preview.finish_calibration(body); return self._send(200, {'ok': True})
            if path == '/api/live/calibration/cancel':
                preview.cancel_calibration(body); return self._send(200, {'ok': True})
            if path == '/api/live/settings':
                message = None
                for key in preview.settings:
                    if key in body: preview.settings[key] = bool(body[key]) if isinstance(preview.settings[key], bool) else float(body[key])
                if 'record' in body and bool(body['record']) != preview.record:
                    preview.record = bool(body['record'])
                    message = '预览版不保存录像文件。' if preview.record else '录像已关闭。'
                    preview.note(('打开' if preview.record else '关闭') + '“同时录像”（预览版不保存文件）')
                return self._send(200, {'ok': True, 'message': message})
            if path == '/api/live/load_mapping':
                with preview.lock: preview.calibration.update(state='done', result=example_result(), message=None)
                preview.note('载入已有标定（示例）')
                return self._send(200, {'ok': True, 'message': '已载入已有标定（示例）。正式版在这里选择 mapping.json。'})
            return self._send(404, {'ok': False, 'error': 'not found'})

    return Handler


class V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6          # so that “localhost” works whether it resolves to ::1 or 127.0.0.1
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description='前端预览服务：回放一段已有录像，冒充实时相机。')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='do not open the browser')
    args = parser.parse_args()
    try:
        import ctypes; ctypes.windll.winmm.timeBeginPeriod(1)   # 1 ms sleep resolution, for even pacing on Windows
    except Exception: pass
    handler = make_handler(Preview()); server = None; port = args.port
    for port in range(args.port, args.port + 20):
        # Windows lets a second process bind a port that is already in use, so ask by connecting instead of by binding.
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=.4): continue
        except OSError: break
    else: raise SystemExit(f'No free port from {args.port} to {port}')
    try: server = ThreadingHTTPServer(('127.0.0.1', port), handler)
    except OSError: raise SystemExit(f'Port {port} is in use')
    if port != args.port: print(f'端口 {args.port} 已被占用（可能已经开着一个窗口），这次用的是 {port}。', flush=True)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        v6 = V6Server(('::1', port), handler); threading.Thread(target=v6.serve_forever, daemon=True).start()
    except OSError: pass
    url = f'http://127.0.0.1:{port}/'
    print(f'前端预览已启动：{url}\n按 Ctrl+C 结束。', flush=True)
    if not args.no_browser: webbrowser.open(url)
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt: pass


if __name__ == '__main__':
    main()
