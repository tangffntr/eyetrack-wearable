"""The console's local HTTP service, driven the way the page drives it: pages, the three streams, the live part on the
synthetic wearer, the record switch, Part 1's endpoints, and a video sent whole or in pieces."""
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from eyetrack.studio import app as studio_app
from eyetrack.studio.live import calibration as live

ROOT = Path(__file__).resolve().parents[1]
KEYS = ('capture', 'source_mode', 'screen', 'calibration', 'record', 'recording', 'settings', 'log', 'active_mapping', 'offline')


def squeezed(monkeypatch, hold=.5, gap=.05, prepare=.3):
    """The real schedule squeezed in time, with a window and minimums to match, so a calibration takes 7 s and not 47."""
    schedule = live.load_schedule(ROOT / 'src' / 'eyetrack' / 'studio' / 'schedule.json')
    for slide in schedule['slides']:
        first = slide['role'] == 'prepare_not_fit'
        slide['duration_s'] = prepare if first else hold; slide['gap_s'] = 0. if first else gap
    schedule['duration_s'] = sum(s['duration_s'] + s['gap_s'] for s in schedule['slides'])
    window = (.22, .45)              # from 0.22 s to 0.45 s of a 0.5 s target
    monkeypatch.setattr(live.LiveCalibration, '__init__', lambda self, s, t, w, o, r=None, **kw: original_init(self, s, t, w, o, r, window, 8, 1))
    return schedule


original_init = live.LiveCalibration.__init__


class Console:
    def __init__(self, base):
        self.base = base

    def get(self, path, headers=None, raw=False):
        request = urllib.request.Request(self.base + path, headers=headers or {})
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            return (body, dict(response.headers)) if raw else json.loads(body)

    def post(self, path, body=None):
        request = urllib.request.Request(self.base + path, data=b'' if body is None else json.dumps(body).encode('utf8'),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=30) as response: return json.load(response)

    def status(self): return self.get('/api/status')

    def until(self, predicate, limit=30):
        began = time.perf_counter(); status = self.status()
        while time.perf_counter() - began < limit:
            status = self.status()
            if predicate(status): return status
            time.sleep(.1)
        return status

    def stream(self, path, seconds=4.):
        """Open a stream and return what came down it in ``seconds``."""
        with socket.create_connection(self.address, timeout=seconds) as s:
            s.sendall(f'GET {path} HTTP/1.1\r\nHost: {self.address[0]}\r\n\r\n'.encode('ascii'))
            s.settimeout(seconds); data = b''
            try:
                while len(data) < 65536:
                    chunk = s.recv(65536)
                    if not chunk: break
                    data += chunk
            except OSError: pass
        return data


@pytest.fixture
def console(tmp_path, monkeypatch):
    (tmp_path / 'configs').mkdir(); (tmp_path / 'configs' / 'eye_experiment.json').write_bytes((ROOT / 'configs' / 'eye_experiment.json').read_bytes())
    studio = studio_app.Studio(tmp_path, ffmpeg=None, synthetic=True)
    studio.schedule = squeezed(monkeypatch)
    server = ThreadingHTTPServer(('127.0.0.1', 0), studio_app.make_handler(studio)); server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=studio.monitor, daemon=True).start()                   # the background checks, as the program runs them
    page = Console(f'http://127.0.0.1:{server.server_address[1]}'); page.address = server.server_address; page.studio = studio
    yield page
    studio.monitoring = False; studio.stop_capture(); server.shutdown(); server.server_close()


def test_the_page_and_its_scripts_are_served(console):
    html, headers = console.get('/', raw=True)
    assert b'<html lang="zh-CN"' in html and 'charset=utf-8' in headers['Content-Type'] and headers['Cache-Control'] == 'no-store'
    for name in ('app.js', 'bubble.js', 'targets.js'):
        assert b'function' in console.get('/' + name, raw=True)[0]
    for path in ('/nope.js', '/api/offline/video/gaze', '/stream/scene', '/stream/gaze', '/stream/eye'):
        with pytest.raises(urllib.error.HTTPError) as caught: console.get(path)
        assert caught.value.code == 404, path                                   # no capture, nothing to stream
    status = console.status()
    assert all(key in status for key in KEYS) and status['source_mode'] == 'synthetic' and not status['capture']['running']
    assert console.get('/api/live/calibrations') == []
    # what the page says about the calibration is what the schedule does
    web = ROOT / 'src' / 'eyetrack' / 'web'
    schedule = live.load_schedule(ROOT / 'src' / 'eyetrack' / 'studio' / 'schedule.json')
    html = (web / 'index.html').read_text(encoding='utf8'); script = (web / 'app.js').read_text(encoding='utf8')
    assert f'开始标定（约 {round(schedule["duration_s"])} 秒）' in html and '依次出现 13 个目标' in html
    assert {s['duration_s'] for s in schedule['slides'] if s['role'] != 'prepare_not_fit'} == {3.} and '每个停留 3 秒' in html
    assert f'var MIN_STABLE = {live.MIN_EYE};' in script and 'id="rDetected"' in html
    bubble = (web / 'bubble.js').read_text(encoding='utf8')
    assert 'uCanvas.y - gl_FragCoord.y' in bubble                                  # the picture is drawn from its top row down
    assert 'GP.Tracker(settings, status.capture.scene_size' in script and 'REF_W / this.scene[0]' in bubble   # the bubble takes the picture's own size


def test_a_camera_far_slower_than_its_format_is_said_once_in_the_log(console):
    assert console.post('/api/live/start', {})['ok']
    status = console.until(lambda s: s['capture']['eye_fps'] > 50)
    assert 20 < status['capture']['eye_detected_fps'] <= status['capture']['eye_fps'] + 1
    capture = console.studio.capture
    capture.eye.fps, capture.eye.name, capture.eye.size = 1000., 'USB Camera', (320, 240)   # as if the format had promised 1000 frames a second
    capture.eye.rate = lambda: 120.; capture.started -= studio_app.RATE_CHECK_S + 1
    console.studio._watch(); console.studio._watch()
    said = [line for line in console.status()['log'] if '实际只送来约' in line]
    assert len(said) == 1 and '眼相机“USB Camera”按 320×240 @ 1000 帧/秒打开，实际只送来约 120 帧/秒' in said[0]


def test_capture_streams_check_calibration_and_preview_on_the_synthetic_wearer(console):
    assert console.post('/api/live/check', {'on': True})['ok'] is False and '请先启动采集' in console.post('/api/live/check', {'on': True})['error']
    assert console.post('/api/live/calibrate')['ok'] is False
    assert console.post('/api/live/start', {'scene': '', 'eye': ''}) == {'ok': True}
    assert console.post('/api/live/start', {})['ok'] is False                     # already running
    status = console.until(lambda s: s['capture']['scene_fps'] > 5 and s['capture']['eye_fps'] > 50 and s['capture']['scene_size'])
    assert status['capture']['running'] and status['capture']['source'] == 'synthetic'
    assert status['capture']['scene_size'] == [960, 540] and status['capture']['eye_size'] == [320, 240]
    scene = console.stream('/stream/scene', 3.)
    head, _, jpeg = scene.partition(b'\r\n\r\n')
    assert head.startswith(b'HTTP/1.1 200') and b'multipart/x-mixed-replace; boundary=frame' in head
    assert b'X-Frame-Time: ' in jpeg and b'\r\n\r\n\xff\xd8' in jpeg and b'\r\n--frame\r\n' in jpeg       # more than one frame
    eye = console.stream('/stream/eye', 1.5)
    assert b'\r\n\r\n\xff\xd8' in eye
    gaze = console.stream('/stream/gaze', 2.5)
    assert b'event: gaze\ndata: [{' in gaze and b'"s":' in gaze

    assert console.post('/api/live/check', {'on': True}) == {'ok': True}
    status = console.until(lambda s: any('检查屏幕：屏幕已识别' in line for line in s['log']))     # noted by the background check, a moment later
    assert status['screen']['found'] and status['screen']['markers'] == 4 and status['screen']['target_score'] >= .65
    assert console.post('/api/live/check', {'on': False}) == {'ok': True}

    began = console.post('/api/live/calibrate')
    assert began['ok'] and began['token'] and 0 < began['schedule']['duration_s'] < 10
    assert console.post('/api/live/calibrate')['ok'] is False                    # one at a time
    schedule = console.studio.schedule; offset = 0.
    start = time.perf_counter()
    for slide in schedule['slides']:                                            # the page: report every target as it is drawn
        while time.perf_counter() < start + offset: time.sleep(.005)
        assert console.post('/api/live/shown', {'token': began['token'], 'target_id': slide['target_id']}) == {'ok': True}
        offset += slide['duration_s'] + slide['gap_s']
    while time.perf_counter() < start + schedule['duration_s']: time.sleep(.01)
    assert console.post('/api/live/calibration/done', {'token': began['token']}) == {'ok': True}
    assert console.post('/api/live/calibration/cancel', {'token': began['token']}) == {'ok': True}   # too late to cancel: the result stands
    status = console.until(lambda s: s['calibration']['state'] == 'done' and s['active_mapping'] == s['calibration']['folder'])   # announced by the background check
    assert status['calibration']['state'] == 'done' and status['calibration']['result']['fit_points'] == 9
    # The held-out target is shown in real time and the frames that fall into its window depend on the machine's load:
    # in full test runs three came instead of four (2026-12-14, 2026-12-15), while the calibration itself was fine.
    assert status['calibration']['result']['held_out']['samples'] >= 3
    saved = console.get('/api/live/calibrations')
    assert [s['folder'] for s in saved] == [status['calibration']['folder']] and saved[0]['held_out_median'] is not None
    mapped = console.stream('/stream/gaze', 1.5)
    assert b'mapped_in_support' in mapped or b'extrapolated' in mapped          # the tracker now maps the eye to the screen
    status = console.until(lambda s: any('屏幕标定完成' in line for line in s['log']))
    assert any('屏幕标定完成：独立检验点偏差中位数' in line for line in status['log'])

    # the saved mapping is loaded again like any other: stop, start, name its folder
    assert console.post('/api/live/stop') == {'ok': True}
    assert console.post('/api/live/start', {}) == {'ok': True}
    wrong = console.post('/api/live/load_mapping', {'folder': 'live-nothing-here'})
    assert wrong['ok'] is False and '载入失败' in wrong['error']
    loaded = console.post('/api/live/load_mapping', {'folder': saved[0]['folder']})
    assert loaded['ok'] and saved[0]['folder'] in loaded['message']
    assert console.status()['calibration']['state'] == 'done' and console.status()['active_mapping'] == saved[0]['folder']

    # the record switch and the bubble settings
    assert console.post('/api/live/settings', {'radius': 90, 'trail_ms': 300, 'eye_inset': True, 'record': True})['message'].startswith('开始录像')
    status = console.until(lambda s: s['record'] and s['recording'])
    assert status['settings']['radius'] == 90. and status['settings']['trail_ms'] == 300. and status['settings']['eye_inset'] is True
    assert 'readouts' in status['settings'] and 'record' not in status['settings']
    folder = console.studio.root / 'recordings' / status['recording']
    time.sleep(1.)
    assert console.post('/api/live/settings', {'record': False})['message'] == '录像已关闭。'
    assert console.status()['record'] is False and console.status()['recording'] is None
    assert (folder / 'eye.mjpeg').stat().st_size > 1000 and (folder / 'environment.mjpeg').is_file() and (folder / 'diagnostics.txt').is_file()
    assert 'synthetic' in (folder / 'diagnostics.txt').read_text(encoding='utf8')

    # a calibration that is cancelled while it runs ends without a result; the mapping in use stays
    again = console.post('/api/live/calibrate'); assert again['ok']
    time.sleep(.5)
    assert console.post('/api/live/calibration/cancel', {'token': again['token'], 'reason': 'Esc'}) == {'ok': True}
    assert console.status()['calibration']['state'] == 'idle' and any('已中止' in line for line in console.status()['log'])
    assert console.studio.capture.tracker.mapping() is not None              # the mapping that was loaded is still the one in use
    assert console.post('/api/live/stop') == {'ok': True}
    with pytest.raises(urllib.error.HTTPError): console.get('/stream/scene')
    assert console.status()['record'] is False                                 # the switch is back to off, as it started


def test_stopping_the_capture_while_a_recording_is_on_ends_the_recording(console):
    """Until 2026-12-16 this stopped half-way: the recorder was never stopped, the cameras stayed busy in the
    background and the recording was not written to its end."""
    assert console.post('/api/live/start', {})['ok'] is True
    console.until(lambda s: s['capture']['eye_fps'] > 30)
    assert console.post('/api/live/settings', {'record': True})['message'].startswith('开始录像')
    status = console.until(lambda s: s['record'] and s['recording'])
    folder = console.studio.root / 'recordings' / status['recording']
    time.sleep(1.)
    assert console.post('/api/live/stop') == {'ok': True}
    status = console.status()
    assert status['capture']['running'] is False and status['recording'] is None and status['record'] is True      # the switch stays as it was
    assert (folder / 'eye.mjpeg').stat().st_size > 1000 and (folder / 'diagnostics.txt').is_file()
    assert any('停止采集，录像写完' in line for line in status['log']) and not any('后台检查出错' in line for line in status['log'])
    with pytest.raises(urllib.error.HTTPError): console.get('/stream/scene')
    assert console.post('/api/live/stop') == {'ok': True}                                                 # stopping twice is all right
    # started again at once, the switch still on: the second recording gets a folder of its own
    assert console.post('/api/live/start', {})['ok'] is True
    status = console.until(lambda s: s['recording'])
    again = console.studio.root / 'recordings' / status['recording']
    assert again != folder and console.status()['record'] is True
    assert console.post('/api/live/settings', {'record': False})['message'] == '录像已关闭。'
    assert (again / 'diagnostics.txt').is_file()
    assert console.post('/api/live/stop') == {'ok': True}


def test_a_camera_that_dies_while_a_recording_is_on_still_ends_the_recording(console):
    """The background check stops the capture when a camera dies; with the record switch on that used to fail in
    the background the same way, every quarter of a second, and nothing was ever stopped."""
    assert console.post('/api/live/start', {})['ok'] is True
    console.until(lambda s: s['capture']['eye_fps'] > 30)
    assert console.post('/api/live/settings', {'record': True})['message'].startswith('开始录像')
    status = console.until(lambda s: s['recording'])
    folder = console.studio.root / 'recordings' / status['recording']
    scene = console.studio.capture.scene
    scene.error = 'the camera is gone'                   # pretend the scene camera died, and its thread ended with it
    scene.stop()
    status = console.until(lambda s: not s['capture']['running'] and s['recording'] is None)
    assert (folder / 'diagnostics.txt').is_file() and any('采集中断' in line for line in status['log'])
    assert not any('后台检查出错' in line for line in status['log'])
    assert console.post('/api/live/stop') == {'ok': True}


def test_offline_endpoints_say_what_is_wrong_and_a_video_is_sent_in_pieces(console, tmp_path):
    assert console.post('/api/offline/open', {'path': 'nowhere'})['ok'] is False
    assert '找不到这个路径' in console.post('/api/offline/open', {'path': 'nowhere'})['error']
    assert '请先选择录像' in console.post('/api/offline/analyze', {'options': {}})['error']
    assert console.post('/api/offline/answer', {'value': 'card'})['ok'] is False
    assert console.post('/api/offline/render', {'start': 1})['ok'] is False
    assert console.post('/api/offline/cancel') == {'ok': True} and console.post('/no/such/endpoint')['ok'] is False
    videos = tmp_path / 'videos'; (videos / 'web').mkdir(parents=True)
    original, copy = videos / '01_二维瞳孔椭圆.mp4', videos / 'web' / '01_二维瞳孔椭圆.mp4'
    original.write_bytes(bytes(range(256)) * 40); copy.write_bytes(b'web copy' * 30)
    (videos / 'preview_pupil_00s.jpg').write_bytes(b'\xff\xd8jpg'); (videos / 'preview_pupil_10s.jpg').write_bytes(b'\xff\xd8later')
    console.studio.offline.output = tmp_path                                     # as if a job had rendered into this folder
    body, headers = console.get('/api/offline/video/pupil', raw=True)
    assert body == copy.read_bytes() and headers['Content-Type'] == 'video/mp4' and headers['Accept-Ranges'] == 'bytes'
    copy_bytes = copy.read_bytes(); n = len(copy_bytes)
    for ask, expected, content_range in (('bytes=0-9', copy_bytes[:10], f'bytes 0-9/{n}'), (f'bytes={n - 10}-', copy_bytes[-10:], f'bytes {n - 10}-{n - 1}/{n}'),
                                         ('bytes=-5', copy_bytes[-5:], f'bytes {n - 5}-{n - 1}/{n}')):
        body, headers = console.get('/api/offline/video/pupil', {'Range': ask}, raw=True)
        assert body == expected and headers['Content-Range'] == content_range, ask
    with pytest.raises(urllib.error.HTTPError) as caught: console.get('/api/offline/video/pupil', {'Range': 'bytes=999-'})
    assert caught.value.code == 416
    with pytest.raises(urllib.error.HTTPError) as caught: console.get('/api/offline/video/model')
    assert caught.value.code == 404                                               # not rendered
    assert console.get('/api/offline/still/pupil', raw=True)[0] == b'\xff\xd8later'   # the second still, as a picture of the video
    copy.unlink()
    assert console.get('/api/offline/video/pupil', raw=True)[0] == original.read_bytes()   # no browser copy: the original is sent


def test_the_dashboard_and_the_workbook_are_served_once_they_exist(console, tmp_path):
    def missing(path, words):
        with pytest.raises(urllib.error.HTTPError) as caught: console.get(path)
        assert caught.value.code == 404 and words in json.load(caught.value)['error'], path
    missing('/api/offline/dashboard', '还没有眼动指标')                              # nothing analysed in this session
    missing('/api/offline/export', '还没有可以导出的 Excel')
    console.studio.offline.output = tmp_path; console.studio.offline.recording = tmp_path / 'outputs' / 'UVC-dual-7'
    (tmp_path / 'metrics').mkdir()
    (tmp_path / 'metrics' / 'dashboard.json').write_text('{"version": 1, "quality": {"levels": {}}}', encoding='utf8')
    body, headers = console.get('/api/offline/dashboard', raw=True)
    assert json.loads(body)['quality'] == {'levels': {}} and headers['Content-Type'].startswith('application/json')
    (tmp_path / 'metrics' / '眼动数据.xlsx').write_bytes(b'PK\x03\x04 the workbook')
    body, headers = console.get('/api/offline/export', raw=True)
    assert body == b'PK\x03\x04 the workbook' and headers['Content-Type'] == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    assert headers['Content-Disposition'] == "attachment; filename=\"eye-movement-data-UVC-dual-7.xlsx\"; filename*=UTF-8''%E7%9C%BC%E5%8A%A8%E6%95%B0%E6%8D%AE-UVC-dual-7.xlsx"
    assert headers['Cache-Control'] == 'no-store'
    dashboard = (ROOT / 'src' / 'eyetrack' / 'web' / 'dashboard.js').read_text(encoding='utf8')
    assert "href: '/api/offline/export'" in dashboard                                     # the page's export button asks for exactly this
