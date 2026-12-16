"""Part 1 of the program: a phone recording in, three videos and an accuracy report out.

Each step runs one of the existing commands in a subprocess, so a crash in one step cannot bring the console
down and the commands keep working on their own. Recordings are only read; everything is written to a new
folder ``outputs/console-<time>-<recording>/`` (``session.json``, ``eye/``, ``targets/``, ``mapping/``, ``videos/``).

On a machine with several processors the steps go side by side where they can: looking for the card or for
the screen targets needs no eye sample, so it runs while the pupils are found; the three videos are made at
the same time. What comes out is the same either way.
"""
from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ..parallel import worker_count
from .. import objects as objects_module
from ..workbook import NAME as WORKBOOK_NAME

REQUIRED = ('eye.mjpeg', 'eye-frames.csv', 'environment.mjpeg', 'environment-frames.csv')
SAMPLE_FRAMES = 60          # scene frames looked at to tell a card calibration from a slide calibration
MIN_HITS = 3                # hits in the sample below which a kind of calibration counts as absent
TASK_PAD_S = .5             # the task segment is taken to start this long after the last calibration hold
STAGES = ('识别标定方式', '眼动检测', '标定', '目标检测', '指标分析', '生成视频')
STAGE_OBJECTS, STAGE_METRICS, STAGE_VIDEOS = 3, 4, 5
PROCESSED = re.compile(r'Processed (\d+)/(\d+) frames')
COUNTED = re.compile(r'(\d+) / (\d+)$')
RENDERED = re.compile(r'progress (pupil|model|gaze) (\d+) (\d+)')
OBJECT_PROGRESS = re.compile(r'progress objects (\d+) (\d+)')
OBJECT_VIDEO_PROGRESS = re.compile(r'progress objects-video (\d+) (\d+)')
VALIDATION_VIDEO = '04_标定验证叠加视频.mp4'
OBJECT_VIDEO = objects_module.VIDEO_NAME
VIDEOS = {'pupil': '01_二维瞳孔椭圆.mp4', 'model': '02_三维眼模型.mp4', 'gaze': '03_场景注视叠加.mp4',
          'validation': VALIDATION_VIDEO, 'objects': OBJECT_VIDEO}
METHOD_ZH = {'card': '卡片标定', 'slides': '幻灯片标定', 'mapping': '已有的标定文件'}
CONFIG = 'configs/eye_experiment.json'
ONE_PHASE = 'one phase'     # how the card calibration's report says that every dwell was fitted
SIDE_BY_SIDE = 3            # worker processes from which on the card or the targets are looked for while the pupils are
MISMATCH = re.compile(r'Target plateau count (\d+) does not match expected (\d+)')      # the recording and the chosen slide manifest disagree
EXPLAINED = (                                             # errors the commands raise, said in Chinese for the user
    (MISMATCH, '录像里找到 {0} 个目标段，清单里有 {1} 个目标，对不上：这份录像可能不是按这份幻灯片清单录的。'),
    (re.compile(r"Segment (\d+) does not match slide (\d+)"), '找到的第 {0} 个目标段和清单的第 {1} 张幻灯片对不上：请确认这份录像用的是哪份清单。'),
    (re.compile(r'Missing usable calibration target'), '没有足够可用的标定目标：佩戴者可能没有看每个目标的中心，或者显示器没有完整出现在场景画面里。'),
    (re.compile(r'Too few stable calibration points'), '稳定的标定点太少，这份录像需要重新录标定。'),
    (re.compile(r'No target segment was found'), '场景画面里没有找到屏幕上的标定目标：这份录像里可能没有幻灯片标定，或者显示器没有完整出现在场景画面里。'),
    (re.compile(r'Marker detected in too few scene frames'), '场景画面里很少看到标定卡片：录制时卡片要一直在场景相机前，并且拍清楚。'),
    (re.compile(r'No dwell where the marker was still'), '没有找到卡片静止足够久的停留段：每个位置把卡片举稳两三秒再换位置。'),
    # Two messages from the card calibration, by whether the phases were stated ("阶段分界" filled in) or found.
    (re.compile(r'Only (\d+) stable fit dwells in the first phase'),
     '分界点之前举稳的停留段只有 {0} 个，至少要 6 个：检查“卡片标定的阶段分界”里填的秒数对不对（留空时程序按卡片离开画面自动划分），或者重新录一次卡片标定，每个位置举稳。'),
    (re.compile(r'Only (\d+) of (?:the )?(\d+) dwells are stable'),
     '一共找到 {1} 个停留段，其中举稳、可以用来拟合的只有 {0} 个，至少要 6 个：重新录一次卡片标定，卡片举在离眼睛 50–60 厘米处，每个位置举稳一两秒、眼睛看着码中心的黑方块，再换下一个位置。'),
    (re.compile(r'All frames failed'), '所有眼帧的瞳孔检测都失败了：看眼相机画面里眼睛清不清楚、瞳孔在不在画面里。'),
    (re.compile(r'No 3D model results returned'), '三维眼模型没有给出结果：eye 文件夹里的 failures.csv 写了原因。'),
    (re.compile(r'No input frames'), '录像里读不到眼帧：检查 eye.mjpeg 和 eye-frames.csv 是否完整。'),
    (re.compile(r'Cannot decode'), '有画面解不开，录像文件可能不完整。'),
    (re.compile(r'Time range selects fewer than two scene frames'), '这一段太短，里面不到两个场景帧：把起点提前一点，或者把终点推后。'),
)


def explain(last_line):
    """The last line a failed command wrote, in Chinese when it is one of the known errors."""
    for pattern, text in EXPLAINED:
        m = pattern.search(last_line)
        if m: return text.format(*(m.group(i) for i in range(1, (m.lastindex or 0) + 1)))
    return last_line


class JobError(Exception):
    """The job cannot go on; the message is shown to the user as it is."""


def find_recording(folder):
    """The folder that holds a recording's four files: ``folder`` itself, or the single one below it."""
    folder = Path(folder)
    if all((folder / name).is_file() for name in REQUIRED): return folder
    below = [p for p in folder.iterdir() if p.is_dir() and all((p / name).is_file() for name in REQUIRED)] if folder.is_dir() else []
    return below[0] if len(below) == 1 else None


def extract_zip(zip_path, folder):
    """Unpack a recording zip into the new folder ``folder``. Every member has to stay inside it."""
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (folder / member.filename).resolve()
            if folder.resolve() not in target.parents: raise JobError(f'压缩包里有不该有的路径：{member.filename}')
            if member.is_dir(): target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open('wb') as dest: shutil.copyfileobj(source, dest, 1 << 20)


def safe_name(text):
    """A file name made of letters, digits, dash, underscore and dot; ``fallback`` when nothing is left."""
    keep = re.sub(r'[^\w.\-]+', '-', str(text), flags=re.UNICODE).strip('-.')
    return keep[:80] or 'recording'


def end_process(process):
    """End a command and everything it started (its worker processes, ffmpeg): the whole tree of it."""
    if process.poll() is None and sys.platform == 'win32':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
    if process.poll() is None:
        try: process.kill()
        except OSError: pass
    try: process.wait(timeout=10)
    except subprocess.TimeoutExpired: pass


def manifests(root):
    """Every slide manifest in ``calibration/`` with the number of targets it expects."""
    out = []
    for path in sorted(Path(root).glob('calibration/**/target_manifest.json')):
        try:
            slides = json.loads(path.read_text(encoding='utf-8-sig')).get('slides', [])
            expected = sum(1 for s in slides if s.get('kind') == 'target' and s.get('role') != 'prepare_not_fit')
        except (OSError, ValueError, AttributeError): continue
        out.append({'path': path, 'label': str(path.parent.relative_to(root)).replace('\\', '/') or path.parent.name, 'targets': expected})
    return out


class OfflineJob:
    """One recording on its way to three videos. The work runs in a thread; the console reads :meth:`snapshot`."""

    def __init__(self, root, python=sys.executable, ffmpeg=None):
        self.root, self.python, self.ffmpeg = Path(root), python, ffmpeg
        self.lock = threading.RLock(); self.thread = None; self.processes = set(); self.cancelled = False
        self.manifest_list = manifests(root); self.reset()

    def reset(self):
        self.state = 'idle'; self.recording = self.source = self.output = self.eye_run = self.mapping = self.recovery = None
        self.progress = [None] * 6; self.lines = []; self.needs = None; self.result = self.error = self.detail = None
        self.method = None; self.manifest = None; self.manifest_rejected = None; self.options = {}; self.probe = None; self.range = [None, None]
        self.texts = [None] * 6; self.failure = None
        self.objects_state = None                                 # 'detected', 'off' or 'no_model': whether, and why not, objects were looked for
        self.metrics_range = None                                   # which task segment the metrics were computed for
        self.eyes_done = threading.Event(); self.eyes_done.set()      # closed again while the pupils are being found
        self.halt = threading.Event()                                  # set when the eye samples failed: the step beside it stops

    def note(self, text):
        with self.lock:
            self.lines.append(f'{time.strftime("%H:%M:%S")}  {text}'); del self.lines[:-200]

    def busy(self):
        return self.state in ('working', 'rendering')

    def _set(self, **fields):
        with self.lock:
            for key, value in fields.items(): setattr(self, key, value)

    def _stage(self, index, progress, detail):
        """Stage ``index`` has come ``progress`` of its way (None leaves that as it was) and is now doing
        ``detail`` (None: it is doing nothing). What the page shows as the current activity is what the
        stages that are doing something are doing, joined; two of them can be busy at the same time."""
        with self.lock:
            if progress is not None: self.progress[index] = progress
            self.texts[index] = detail
            busy = [text for text in self.texts if text]
            if busy: self.detail = ' ｜ '.join(busy)

    def _fail(self, message):
        self._set(state='failed', error=message, detail=message, needs=None); self.note(f'中止：{message}')

    def _start(self, target):
        self.thread = threading.Thread(target=target, daemon=True, name='offline'); self.thread.start()

    def open(self, name=None, folder=None, stream=None):
        """Take a recording: the bytes of a zip on ``stream`` (unpacked into a new folder under ``recordings/``),
        or a folder that is used where it is."""
        if self.busy(): raise JobError('上一个录像还在处理，请等它结束。')
        self.reset()
        try:
            if stream is not None:
                stem = safe_name(Path(name or 'recording.zip').stem)
                target = self.root / 'recordings' / stem
                if target.exists(): raise JobError(f'recordings\\{stem} 已经存在。换个压缩包文件名，或直接填写已有文件夹的路径。')
                self._set(state='working', detail='正在接收压缩包…'); self.note(f'接收压缩包 {name}')
                target.parent.mkdir(parents=True, exist_ok=True); temp = target.with_name(target.name + '.upload.zip')
                with temp.open('wb') as dest: shutil.copyfileobj(stream, dest, 1 << 20)
                target.mkdir()
                try: extract_zip(temp, target)
                finally: temp.unlink(missing_ok=True)
                recording = find_recording(target)
                if recording is None:
                    shutil.rmtree(target, ignore_errors=True)
                    raise JobError('压缩包里没有录像的四个文件：eye.mjpeg、eye-frames.csv、environment.mjpeg、environment-frames.csv。')
            else:
                given = folder.strip().strip('"'); path = Path(given)
                if not path.is_absolute():                               # a relative path is taken from the project folder
                    unpacked = self.root / 'recordings' / given
                    path = unpacked if path.parent == Path('.') and unpacked.exists() else self.root / path    # a bare name: the recordings folder first
                if not path.exists(): raise JobError(f'找不到这个路径：{path}')
                if path.is_file():
                    if path.suffix.lower() != '.zip': raise JobError('请填写录像文件夹的路径，或者录像的 zip 压缩包。')
                    target = self.root / 'recordings' / safe_name(path.stem)
                    if target.exists(): raise JobError(f'recordings\\{target.name} 已经存在。直接填写那个文件夹的路径即可。')
                    self._set(state='working', detail='正在解压…'); self.note(f'解压 {path}')
                    target.mkdir(parents=True); extract_zip(path, target)
                    recording = find_recording(target)
                    if recording is None:
                        shutil.rmtree(target, ignore_errors=True)
                        raise JobError('压缩包里没有录像的四个文件：eye.mjpeg、eye-frames.csv、environment.mjpeg、environment-frames.csv。')
                else:
                    recording = find_recording(path)
                    if recording is None: raise JobError('这个文件夹里没有录像的四个文件：eye.mjpeg、eye-frames.csv、environment.mjpeg、environment-frames.csv。')
        except (JobError, OSError, zipfile.BadZipFile) as error:
            self._fail(str(error) if isinstance(error, JobError) else f'打不开录像：{error}'); raise JobError(self.error) from None
        self.manifest_list = manifests(self.root)
        self._set(recording=recording, source=str(recording), state='idle', error=None,
                  detail=f'已选择录像 {recording.name}。确认标定方式后点“分析录像”。')
        self.note(f'已选择录像 {recording}')

    def analyze(self, options=None):
        """Start (or, after a question was answered, go on with) the first three stages in a thread."""
        if self.busy(): raise JobError('正在处理，请稍等。')
        if self.recording is None: raise JobError('请先选择录像。')
        options = dict(options or {})
        mode, mapping = str(options.get('cal_mode') or 'auto'), str(options.get('mapping_path') or '').strip()
        objects_on = 'objects' not in options or options['objects'] is not False
        changed = mode != str(self.options.get('cal_mode') or 'auto') or mapping != str(self.options.get('mapping_path') or '').strip() \
            or objects_on != ('objects' not in self.options or self.options['objects'] is not False)
        if self.needs is None or changed:                           # a fresh run (another way of calibration chosen): a fresh output folder
            recording, source = self.recording, self.source; self.reset(); self._set(recording=recording, source=source)
        else:
            self._set(needs=None, error=None)                    # going on after an answer: finished stages are kept
        self.options.update(options); self.cancelled = False
        self._set(state='working', result=None)
        self._start(self._analyze)

    def answer(self, value):
        """The user's answer to ``needs``: a calibration kind, or which manifest to use."""
        kind = (self.needs or {}).get('kind')
        if self.state != 'needs_choice' or not kind: raise JobError('现在没有等待回答的问题。')
        if kind == 'calibration_mode':
            if value not in ('card', 'slides'): raise JobError('未知的标定方式。')
            self._set(method=value)
        elif kind == 'manifest':
            chosen = [m for m in self.needs['options'] if m['path'] == value]
            if not chosen: raise JobError('未知的幻灯片清单。')
            self._set(manifest=Path(value), manifest_rejected=None)
        self.analyze({'cal_mode': value} if kind == 'calibration_mode' else None)     # the same way as before: go on, nothing is done again

    def render(self, start, end, validation=True, objects_video=True):
        """Render the existing outputs, with optional calibration validation and object annotation."""
        if self.state not in ('ready', 'done'): raise JobError('先完成分析，再生成视频。')
        if self.busy(): raise JobError('正在处理，请稍等。')
        try: start = float(start)
        except (TypeError, ValueError): raise JobError('起点要填秒数。') from None
        end = None if end in (None, '') else float(end)
        duration = (self.result or {}).get('duration_s')
        if start < 0 or (duration is not None and start >= duration): raise JobError(f'起点要在 0 到 {duration:g} 秒之间。')
        if end is not None and (end <= start or (duration is not None and end > duration)): raise JobError(f'终点要大于起点，且不超过 {duration:g} 秒。')
        self._set(range=[start, end], state='rendering', error=None, needs=None, include_validation=validation,
                  include_objects_video=objects_video); self.progress[STAGE_VIDEOS] = 0.
        self.cancelled = False; self._start(self._render)

    def cancel(self):
        """Stop the running commands and whatever they started; the job ends as failed, with what exists kept."""
        self.cancelled = True
        for process in list(self.processes): end_process(process)

    def _run(self, arguments, parsers=(), workers=None):
        """Run one of the existing commands from the project folder. Its output lines go to the log; every
        parser turns a line into a progress fraction for the stage bar. ``workers`` is the number of
        processes the command may spread its frames over (by default whatever the machine has)."""
        command = [self.python, *arguments]; self.note('$ ' + ' '.join(arguments))
        environment = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}
        if workers is not None: environment['EYETRACK_WORKERS'] = str(workers)
        process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace', env=environment)
        with self.lock: self.processes.add(process)
        tail = []
        try:
            for line in process.stdout:
                line = line.rstrip(); self.note(line); tail = (tail + [line])[-6:]
                for parser in parsers:
                    found = parser(line)
                    if found is not None: yield found
                if self.cancelled or self.halt.is_set(): raise JobError('已取消。')
        except JobError:
            end_process(process); raise
        finally:
            with self.lock: self.processes.discard(process)
            process.stdout.close()
        process.wait()                                                # the exit status is only final once the process is reaped
        if self.cancelled or self.halt.is_set(): raise JobError('已取消。')   # killed from here: its last line was never read
        if process.returncode:
            last = next((t for t in reversed(tail) if t.strip()), '')          # the error line comes last; all of it is in the log
            failure = JobError(f'这一步出错了（退出码 {process.returncode}）：{explain(last[-300:])}')
            failure.last_line = last[-300:]                                    # what the command said, for a step that can react to it
            raise failure from None

    def _prepare(self):
        """A new output folder with the session configuration of the eye detection in it."""
        base = f'console-{time.strftime("%Y%m%d-%H%M%S")}-{safe_name(self.recording.name)}'
        for n in range(100):
            output = self.root / 'outputs' / (base if n == 0 else f'{base}-{n}')
            if not output.exists(): break
        output.mkdir(parents=True)
        config = json.loads((self.root / CONFIG).read_text(encoding='utf8'))
        config['recording_dir'] = str(self.recording); config['output_dir'] = str(output)
        (output / 'session.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf8')
        self._set(output=output, eye_run=output / 'eye', mapping=output / 'mapping', recovery=output / 'targets')
        self.note(f'输出目录 {output.relative_to(self.root)}')

    def _probe(self):
        """Look at scene frames spread over the recording: is the marker card in view, is the slide on a screen?"""
        from concurrent.futures import ThreadPoolExecutor
        from ..marker import detect_marker, make_detector
        from ..recording import read_index, read_jpeg
        from ..scene_targets import detect_scene
        records = read_index(self.recording / 'environment-frames.csv'); detector = make_detector()
        picks = [records[i] for i in np.linspace(0, len(records) - 1, min(SAMPLE_FRAMES, len(records))).astype(int)]
        def look(record):
            with (self.recording / 'environment.mjpeg').open('rb') as stream: data = read_jpeg(stream, record)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None: return False, False
            slide = detect_scene(image)[0]
            return detect_marker(image, detector)['detected'], bool(slide.get('markers_found') and slide.get('target_score', 0) >= .65)
        hits = [0, 0]; done = 0
        with ThreadPoolExecutor(6) as pool:
            for marker, target in pool.map(look, picks):
                if self.cancelled: raise JobError('已取消。')
                hits[0] += marker; hits[1] += target; done += 1
                self._stage(0, done / len(picks), f'看了 {done}/{len(picks)} 帧：标定卡片 {hits[0]} 次，屏幕目标 {hits[1]} 次')
        self._set(probe={'marker': hits[0], 'target': hits[1], 'frames': len(picks)})
        self.note(f'抽查 {len(picks)} 帧：标定卡片出现 {hits[0]} 次，屏幕目标出现 {hits[1]} 次')
        return hits

    def _analyze(self):
        """The first three stages. A stage that is already done is not run again."""
        try:
            if self.output is None or not (self.output / 'session.json').is_file(): self._prepare()
            if self.method is None: self._choose_method()
            if self.needs: return
            self._set(state='working', texts=[None] * 6, failure=None); self.eyes_done.clear(); self.halt.clear()
            if self.progress[1] == 1: self.eyes_done.set()
            # Looking for the card, or for the targets on the screen, needs no eye sample: with processors to
            # spare, that step goes while the pupils are found, each with a command of its own, and the fit
            # waits for the eye samples.
            beside = self.progress[1] != 1 and self.progress[2] != 1 and self.method != 'mapping' and worker_count() >= SIDE_BY_SIDE
            other = threading.Thread(target=self._beside, name='targets', daemon=True) if beside else None
            if other: other.start()
            try:
                if self.progress[1] != 1: self._detect_eyes()
            except BaseException:
                self.halt.set(); self.eyes_done.set()          # the step beside it has nothing left to wait for
                for process in list(self.processes): end_process(process)
                if other: other.join()
                raise
            self.eyes_done.set()
            if other:
                other.join()
                if self.failure: raise self.failure
            elif self.progress[2] != 1: self._calibrate()
            if self.needs:
                self._set(state='needs_choice'); return             # a question that waited for the eye samples
            if self.cancelled: raise JobError('已取消。')
            self._set(state='working'); self._result()
            if self.progress[STAGE_OBJECTS] != 1: self._objects()
            if self.cancelled: raise JobError('已取消。')
            if self.progress[STAGE_METRICS] != 1:
                # the metrics are for the task segment, as the dashboard says; its suggested start is known by now
                self._metrics((self.result or {}).get('gaze_start'))
                self._attach_metrics()
            self._set(state='ready', detail='分析完成。打开“数据大屏”看指标，或确认任务段的起点后点“生成视频”。'); self.note('分析完成')
        except JobError as error: self._fail(str(error))
        except Exception as error: self._fail(f'处理出错：{type(error).__name__}: {error}')

    def _objects(self):
        """Stage 4: the objects in the scene (turned off, or skipped when the model is not there)."""
        self._stage(STAGE_OBJECTS, 0., '目标检测…')
        if self.options.get('objects') is False:
            self._stage(STAGE_OBJECTS, 1., None); self._set(objects_state='off')
            self.note('没有勾选“识别画面里的目标”，跳过目标检测。'); return
        model = self.root / 'models' / objects_module.MODEL_NAME
        if not model.is_file():
            self._stage(STAGE_OBJECTS, 1., None); self._set(objects_state='no_model')
            self.note(f'没有找到检测模型 models\\{objects_module.MODEL_NAME}（见 models\\README.md），跳过目标检测，指标照常。'); return
        folder = self.output / 'objects'
        if (folder / 'detections_summary.json').is_file():
            if objects_module.current(folder):
                self._stage(STAGE_OBJECTS, 1., None); self._set(objects_state='detected'); self.note('目标检测已经有结果，不重跑。'); return
            # 结果在，但是旧版程序做的（那时输入没有除以 255，框基本不对）：detect 会把它挪到一边，重新检测
            self.note('目标检测的结果来自旧版程序，不能用，重新检测；旧结果挪到一边留底。')
        def parsed(line):
            m = OBJECT_PROGRESS.match(line)
            if m: self._stage(STAGE_OBJECTS, int(m[1]) / max(1, int(m[2])), f'目标检测：{int(m[1]) * 100 // max(1, int(m[2]))}%')
        for _ in self._run(['-m', 'eyetrack.objects', 'detect', '--recording', str(self.recording), '--output', str(folder)], (parsed,)): pass
        self._stage(STAGE_OBJECTS, 1., None); self._set(objects_state='detected')

    def _metrics(self, start=None, end=None):
        """Stage 5: the eye-movement metrics of the task segment (re-run when the segment changes)."""
        mapping = self.mapping / 'mapping.json'
        if not mapping.is_file(): raise JobError('标定没有完成，算不了眼动指标。')
        self._stage(STAGE_METRICS, 0., '计算眼动指标…')
        arguments = ['-m', 'eyetrack.metrics', '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                     '--mapping', str(mapping), '--output', str(self.output / 'metrics')]
        if start is not None: arguments += ['--start', f'{start:g}']
        if end is not None: arguments += ['--end', f'{end:g}']
        if (self.output / 'objects' / 'detections.jsonl').is_file() and objects_module.current(self.output / 'objects'):
            arguments += ['--objects', str(self.output / 'objects')]
        for _ in self._run(arguments): pass
        self.metrics_range = [start, end]
        self._stage(STAGE_METRICS, 1., None)

    def _attach_metrics(self):
        """Put the headline numbers of the metrics into the job's result, for the page."""
        path = self.output / 'metrics' / 'summary.json'
        if not path.is_file(): return
        summary = json.loads(path.read_text(encoding='utf8'))
        quality = summary.get('quality') or {}
        headline = {'range': summary.get('range_s'), 'duration_s': summary.get('duration_s'),
                    'fixations': (summary.get('fixations') or {}).get('count'),
                    'mean_fixation_ms': (summary.get('fixations') or {}).get('mean_ms'),
                    'fix_time_share': (summary.get('fixations') or {}).get('time_share'),
                    'saccades': (summary.get('saccades') or {}).get('count'),
                    'mean_saccade_px': (summary.get('saccades') or {}).get('mean_amplitude_px'),
                    'gaps': (summary.get('gaps') or {}).get('count'),
                    'blinks_per_minute': (summary.get('blinks') or {}).get('per_minute'),
                    'gaze_valid_rate': quality.get('gaze_valid_rate'), 'support_share': quality.get('support_share'),
                    'levels': quality.get('levels'), 'pupil_mean_px': (summary.get('pupil') or {}).get('mean_px'),
                    'objects': summary.get('objects'), 'objects_ignored': summary.get('objects_ignored'),
                    'excel': (self.output / 'metrics' / WORKBOOK_NAME).is_file()}
        self._set(result=dict(self.result, metrics=headline, metrics_range=self.metrics_range),
                  objects_state='outdated' if summary.get('objects_ignored') and self.objects_state == 'detected' else self.objects_state)

    def _beside(self):
        """The calibration step while the eye samples are found, in a thread of its own."""
        try: self._calibrate(max(1, worker_count() - 1))
        except JobError as error: self._set(failure=error)
        except Exception as error: self._set(failure=JobError(f'处理出错：{type(error).__name__}: {error}'))

    def _choose_method(self):
        """Card or slides: told by the user, read from the recording, or told from a sample of scene frames."""
        try: self._method()
        finally: self._stage(0, 1., None)                  # the first stage is over, whatever it found

    def _method(self):
        wanted = str(self.options.get('cal_mode') or 'auto')
        if str(self.options.get('mapping_path') or '').strip(): self._set(method='mapping'); self.progress[0] = 1.; return
        live = self.recording / 'live_calibration.json'
        if wanted == 'auto' and live.is_file():
            self._set(method='slides', manifest=live); self.progress[0] = 1.
            self.note('录像里有现场屏幕标定的记录 live_calibration.json，按它配对标定目标'); return
        if wanted != 'auto': self._set(method=wanted); self.progress[0] = 1.; return
        marker, target = self._probe(); self.progress[0] = 1.
        if marker >= MIN_HITS and target < MIN_HITS: self._set(method='card')
        elif target >= MIN_HITS and marker < MIN_HITS: self._set(method='slides')
        else:
            both = marker >= MIN_HITS and target >= MIN_HITS
            self._set(state='needs_choice', detail='需要你确认这次用的标定方式。',
                      needs={'kind': 'calibration_mode', 'marker': marker, 'target': target,
                   'message': ('既看到了标定卡片，也看到了屏幕上的目标' if both else '既没有看到标定卡片，也没有看到屏幕上的目标') +
                              f'（抽查 {self.probe["frames"]} 帧）。这次用的是哪一种标定？'})

    def _detect_eyes(self):
        self._stage(1, 0., '瞳孔检测和三维眼模型：0%')
        def parsed(line):
            m = PROCESSED.match(line)
            if m: self._stage(1, int(m[1]) / int(m[2]), f'瞳孔检测和三维眼模型：{int(m[1]) * 100 // int(m[2])}%')
        for _ in self._run(['-m', 'eyetrack.cli', '--config', str(self.output / 'session.json'), '--root', str(self.root), '--run-name', 'eye', '--no-preview'], (parsed,)): pass
        if not (self.eye_run / 'samples.csv').is_file(): raise JobError('眼动检测没有写出结果。')
        self._stage(1, 1., None)

    def _calibrate(self, workers=None):
        if self.method == 'mapping':
            path = Path(str(self.options['mapping_path']).strip().strip('"'))
            if not path.is_absolute(): path = self.root / path
            if not path.is_file(): raise JobError(f'找不到已有的标定文件：{path}')
            self._set(mapping=path.parent); self.progress[2] = 1.; self.note(f'使用已有的标定 {path}'); return
        if self.method == 'card': self._card(workers)
        else: self._slides(workers)
        if self.needs: return                                      # the target recovery already done is kept for the answer
        if not (self.mapping / 'mapping.json').is_file(): raise JobError('标定没有写出 mapping.json。')
        self._stage(2, 1., None)

    def _wait_for_eyes(self):
        """The fit pairs the dwells with the eye samples, so it starts once they are there."""
        self.eyes_done.wait()
        if self.cancelled or self.halt.is_set(): raise JobError('已取消。')

    def _card(self, workers=None):
        def parsed(line):
            m = PROCESSED.match(line)
            if m: self._stage(2, .5 * int(m[1]) / int(m[2]), f'识别标定卡片：{int(m[1]) * 100 // int(m[2])}%')
        for _ in self._run(['-m', 'eyetrack.marker_calibration', 'detect', '--recording', str(self.recording), '--output', str(self.recovery)], (parsed,), workers): pass
        self._wait_for_eyes()
        arguments = ['-m', 'eyetrack.marker_calibration', 'fit', '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                     '--detections', str(self.recovery), '--output', str(self.mapping), '--no-overlay']
        breaks = str(self.options.get('breaks') or '').strip()
        if breaks: arguments += ['--breaks', breaks]
        distance = str(self.options.get('card_distance_cm') or '').strip()
        if distance: arguments += ['--card-distance-cm', distance]
        self._stage(2, .5, '把停留段和瞳孔位置配对，拟合映射…')
        for _ in self._run(arguments): pass
        report = self.mapping / 'report.json'
        if report.is_file() and str(json.loads(report.read_text(encoding='utf8')).get('phase_breaks', '')).startswith(ONE_PHASE):
            self.note('卡片没有按阶段拿开（按“卡片离开画面”划分后，第一阶段举稳的停留段不够）：全部停留段都用于拟合，独立检验一项记为“—”。')

    def _slides(self, workers=None):
        def parsed(line):
            m = COUNTED.match(line)
            if m: self._stage(2, .4 * int(m[1]) / int(m[2]), f'逐帧找屏幕上的目标：{int(m[1]) * 100 // int(m[2])}%')
        if not (self.recovery / 'segments.json').is_file():
            for _ in self._run(['scripts/detect_recorded_targets.py', '--recording', str(self.recording), '--output', str(self.recovery)], (parsed,), workers): pass
        known = manifests(self.root); self.manifest_list = known             # a manifest may have been added since the job began
        if self.manifest is None or self.manifest_rejected:
            segments = json.loads((self.recovery / 'segments.json').read_text(encoding='utf8'))
            if not known:
                raise JobError(f'找到 {len(segments)} 个目标段，但项目目录的 calibration 文件夹里没有幻灯片清单（target_manifest.json）。'
                               '这份录像当时用的幻灯片清单要放进 calibration 文件夹里，才能配对标定目标。')
            same = [m for m in known if m['targets'] == len(segments)]
            if self.manifest_rejected is None and len(same) == 1:
                self._set(manifest=same[0]['path']); self.note(f'找到 {len(segments)} 个目标段，对应清单 {same[0]["label"]}')
            else:
                why = self.manifest_rejected or ('没有目标数与之相同的幻灯片清单' if not same else '有多份清单的目标数相同')
                # While the eye samples are still being found the question waits for them: the job goes on until they are there.
                # It is what this stage is doing now, so that it stays in the joined text while the other stage reports.
                self._stage(2, None, '等你选择这份录像用的幻灯片清单。')
                self._set(state='needs_choice' if self.eyes_done.is_set() else 'working', needs={'kind': 'manifest', 'segments': len(segments),
                       'message': f'找到 {len(segments)} 个目标段，但{why}。请选择这份录像用的清单。',
                       'options': [{'path': str(m['path']), 'label': m['label'], 'targets': m['targets']} for m in known]})
                return
        self._wait_for_eyes()
        self._stage(2, .4, '把停留段和瞳孔位置配对，拟合映射…')
        try:
            for _ in self._run(['-m', 'eyetrack.calibration', '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                                '--recovery', str(self.recovery), '--manifest', str(self.manifest), '--output', str(self.mapping), '--no-overlay']): pass
        except JobError as error:                                 # a manifest that does not line up with the recording: ask again, the rest is kept
            m = MISMATCH.search(getattr(error, 'last_line', '') or str(error))
            if not m or len(known) < 2: raise
            shutil.rmtree(self.mapping, ignore_errors=True)      # what the failed attempt began to write in this run's output folder
            name = Path(self.manifest).parent.name
            self._set(manifest=None, manifest_rejected=f'清单 {name} 有 {m[2]} 个目标，和找到的 {m[1]} 个目标段对不上')
            self.note(f'清单对不上：{self.manifest_rejected}，重新选择')
            return self._slides()

    def _figures(self):
        """The three medians of the accuracy report (scene pixels) and what they are based on."""
        folder = self.mapping
        if (folder / 'accuracy_zh.json').is_file():                # slides, a live screen calibration
            s = json.loads((folder / 'accuracy_zh.json').read_text(encoding='utf8'))
            held = s['held_out']
            return {'in_sample': s['in_sample'].get('median_px'), 'cross_validated': s['cross_validated'].get('median_px'), 'held_out': held.get('median_px'),
                    'fit_points': s['fit_points'], 'model_kind': s['model_kind'], 'coverage': s['coverage'],
                    'note': (f"{held['samples']} 个独立检验点。" if held.get('samples') else '这次标定没有可用的独立检验点，第三项无法给出。') +
                            '数字只对标定时屏幕所在的距离有效。'}
        if (folder / 'accuracy_summary.json').is_file():          # a card calibration
            s = json.loads((folder / 'accuracy_summary.json').read_text(encoding='utf8')); held = s['held_out']; far = held['far_from_fit_dwells']
            report = folder / 'report.json'
            one_phase = report.is_file() and str(json.loads(report.read_text(encoding='utf8')).get('phase_breaks', '')).startswith(ONE_PHASE)
            return {'in_sample': s['in_sample']['center_error_px'].get('median_px'), 'cross_validated': s['cross_validated']['center_error_px'].get('median_px'),
                    'held_out': (held['their_center_error_px'] if far else held['center_error_px']).get('median_px') if far or held['dwells'] else None,
                    'fit_points': s['in_sample']['dwells'], 'model_kind': None, 'coverage': None,
                    'note': ('这次录像里卡片没有按阶段拿开，全部停留段都用于拟合，请看留一交叉验证。' if one_phase else '') +
                            ((f'其中 {far} 个离拟合点足够远，算得上独立检验。' if far < held['dwells'] else '') if far else
                             (f"{held['dwells']} 个独立检验停留段都离拟合点不到 {held['near_px']:.0f} 像素，是重复测量，第三项记为“—”。" if held['dwells'] else '这次录制没有走第二阶段的独立检验，第三项记为“—”。')) +
                            '数字只对标定时卡片的距离有效。'}
        return {'in_sample': None, 'cross_validated': None, 'held_out': None, 'fit_points': None, 'model_kind': None, 'coverage': None,
                'note': '这个标定文件夹里没有准确度报告，无法给出数字。'}

    def _task_start(self):
        """Half a second after the last calibration hold ends, or None when the holds are not known."""
        try:
            if self.method == 'card':
                rows = json.loads((self.mapping / 'correspondences.json').read_text(encoding='utf8'))
                return round(max(r['end_s'] for r in rows) + TASK_PAD_S, 2)
            if (self.recovery / 'segments.json').is_file():
                rows = json.loads((self.recovery / 'segments.json').read_text(encoding='utf8'))
                return round(rows[-1]['end_s'] + TASK_PAD_S, 2) if rows else None
        except (OSError, ValueError, KeyError): pass
        return None

    def _result(self):
        from ..recording import read_index
        scenes = read_index(self.recording / 'environment-frames.csv')
        duration = (scenes[-1].host_batch_us - scenes[0].host_batch_us) / 1e6
        label = {'card': '卡片标定', 'slides': '幻灯片标定', 'mapping': '已有的标定'}[self.method]
        figures = self._figures()
        self._set(result={'calibration': dict(figures, method=self.method, method_zh=label), 'duration_s': round(duration, 2),
                          'gaze_start': self._task_start(), 'gaze_end': None, 'videos': None})

    def _render(self):
        start, end = self.range
        order = ('pupil', 'model', 'gaze'); names = {'pupil': '二维瞳孔椭圆', 'model': '三维眼模型', 'gaze': '场景注视叠加'}
        try:
            videos = self.output / 'videos'
            if videos.exists(): shutil.rmtree(videos)                 # rendering again replaces the earlier set
            self._stage(STAGE_VIDEOS, 0., '生成三个视频…')
            parts = {}
            def parsed(line):
                m = RENDERED.match(line)
                if m:
                    # The three videos are made at the same time: how far the stage is, is the mean of how far each of them is.
                    parts[m[1]] = min(1., int(m[2]) / max(int(m[3]), 1))
                    self._stage(STAGE_VIDEOS, .6 * sum(parts.get(kind, 0.) for kind in order) / len(order),
                                '三个视频的进度：' + '、'.join(f'{names[kind]} {int(parts.get(kind, 0.) * 100)}%' for kind in order))
            arguments = ['-m', 'eyetrack.presentation', '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                         '--mapping', str(self.mapping / 'mapping.json'), '--output', str(videos), '--progress']
            if start > 0: arguments += ['--gaze-start', f'{start:g}']
            if end is not None: arguments += ['--gaze-end', f'{end:g}']
            for _ in self._run(arguments, (parsed,)): pass
            validation_warning = None
            if self.include_validation:
                try: self._render_validation(videos)
                except JobError as error:
                    if self.cancelled or self.halt.is_set(): raise
                    validation_warning = f'标定验证叠加视频未生成：{error}'
                    self.note(validation_warning)
            object_warning = None
            if getattr(self, 'include_objects_video', True):
                # The overlay video needs the detections; when there are none, the page says why they are missing.
                if self.objects_state == 'detected' and objects_module.current(self.output / 'objects'):
                    try: self._render_object_video(videos)
                    except JobError as error:
                        if self.cancelled or self.halt.is_set(): raise
                        object_warning = f'目标检测叠加视频未生成：{error}'
                        self.note(object_warning)
                else:
                    object_warning = {'off': '没有生成目标检测叠加视频：这次分析没有勾选“识别画面里的目标”。勾上后再点一次“分析录像”。',
                                      'no_model': f'没有生成目标检测叠加视频：models 文件夹里没有检测模型 {objects_module.MODEL_NAME}（见 models\\README.md），这次分析没有做目标检测。',
                                      'outdated': '没有生成目标检测叠加视频：这次的目标检测结果来自旧版程序（那时输入没有除以 255），不能用。重新点一次“分析录像”会重做检测。'}.get(
                                          self.objects_state, '没有生成目标检测叠加视频：这次分析没有目标检测的结果。')
                    self.note(object_warning)
            self._stage(STAGE_VIDEOS, .96, '转成浏览器能播放的格式…'); self._transcode(videos)
            outputs = self._videos(videos)
            self._set(result=dict(self.result, gaze_start=start, gaze_end=end, videos=outputs,
                                  validation_warning=validation_warning, object_warning=object_warning), state='done')
            # 任务段变了的话，指标按新的范围重算一遍（几秒钟），页面上看到的数字跟着视频走
            if self.metrics_range != [start, end] and (self.output / 'metrics' / 'summary.json').is_file():
                self._stage(STAGE_VIDEOS, .98, '按新的任务段重算眼动指标…')
                try:
                    self._metrics(start, end)
                    self._attach_metrics()
                    self.note(f'指标已按任务段 {start:g}–{"结尾" if end is None else f"{end:g}"} 秒重算。')
                except JobError as error:
                    # 视频已经生成：指标算不出来不算整件事失败，指标还是上一个任务段的，页面上写着它的范围
                    if self.cancelled or self.halt.is_set(): raise
                    self.progress[STAGE_METRICS] = 1
                    self.note(f'新的任务段算不了眼动指标，指标还是上一次的：{error}')
            self._stage(STAGE_VIDEOS, 1., None); self._set(detail=f'{len(outputs)} 个视频已生成。')
        except JobError as error: self._fail(str(error))
        except Exception as error: self._fail(f'生成视频时出错：{type(error).__name__}: {error}')

    def _render_object_video(self, videos):
        """The detected objects, boxed, and the gaze point over the whole recording, for checking the detector."""
        details = videos / 'objects'
        self._stage(STAGE_VIDEOS, .8, '目标检测叠加视频 0%')
        def parsed(line):
            m = OBJECT_VIDEO_PROGRESS.match(line)
            if m:
                fraction = int(m[1]) / max(1, int(m[2]))
                self._stage(STAGE_VIDEOS, .8 + .16 * fraction, f'目标检测叠加视频 {int(fraction * 100)}%')
        for _ in self._run(['-m', 'eyetrack.objects', 'video', '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                            '--mapping', str(self.mapping / 'mapping.json'), '--detections', str(self.output / 'objects'),
                            '--output', str(details)], (parsed,)): pass
        (details / OBJECT_VIDEO).replace(videos / OBJECT_VIDEO)

    def _render_validation(self, videos):
        if self.method not in ('slides', 'card'):
            raise JobError('载入的映射没有本次录像的目标检测记录。请按原录像使用的标定方式重新分析。')
        target_file = 'scene_targets.jsonl' if self.method == 'slides' else 'marker_samples.jsonl'
        if not (self.recovery / target_file).is_file():
            raise JobError('本次录像缺少标定目标检测结果。')
        details = videos / 'validation'
        self._stage(STAGE_VIDEOS, .6, '标定验证叠加视频 0%')
        def parsed(line):
            match = re.fullmatch(r'progress validation (\d+) (\d+)', line)
            if match:
                fraction = int(match[1]) / int(match[2])
                self._stage(STAGE_VIDEOS, .6 + .2 * fraction, f'标定验证叠加视频 {int(fraction * 100)}%')
        arguments = ['-m', 'eyetrack.apply_calibration', '--validation-method', self.method,
                     '--recording', str(self.recording), '--eye-results', str(self.eye_run),
                     '--mapping', str(self.mapping / 'mapping.json'), '--recovery', str(self.recovery),
                     '--output', str(details)]
        for _ in self._run(arguments, (parsed,)): pass
        (details / 'calibrated_scene_overlay.mp4').replace(videos / VALIDATION_VIDEO)

    def open_validation(self):
        with self.lock:
            if self.state != 'done' or not self.output: raise JobError('标定验证视频尚未生成。')
            path = self.output / 'videos' / VALIDATION_VIDEO
            if not path.is_file(): raise JobError('找不到标定验证视频。')
        try: os.startfile(str(path))
        except (OSError, AttributeError) as error: raise JobError(f'无法打开视频：{error}') from None

    def open_dashboard(self):
        """The standalone dashboard page (metrics/数据大屏.html) in the system browser."""
        with self.lock:
            path = self.output / 'metrics' / '数据大屏.html' if self.output else None
            if not path or not path.is_file(): raise JobError('还没有眼动指标：先点“分析录像”。')
        try: os.startfile(str(path))
        except (OSError, AttributeError) as error: raise JobError(f'无法打开数据大屏：{error}') from None

    def excel(self):
        """The workbook of the current analysis and the name it is to be saved under: 逐帧数据 and every
        metric table of the task segment the dashboard shows."""
        with self.lock:
            path = self.output / 'metrics' / WORKBOOK_NAME if self.output else None
            if not path or not path.is_file(): raise JobError('还没有可以导出的 Excel：先点“分析录像”。')
            name = f'眼动数据-{safe_name(self.recording.name)}.xlsx' if self.recording else WORKBOOK_NAME
        return path, name

    def recalculate(self, start, end):
        """Recompute the metrics for another task segment, on the caller's thread (a few seconds)."""
        if self.busy(): raise JobError('正在处理，请稍等。')
        if not self.recording: raise JobError('请先选择录像并分析。')
        if not (self.mapping / 'mapping.json').is_file(): raise JobError('先完成分析，才有指标可重算。')
        try: start = float(start)
        except (TypeError, ValueError): raise JobError('起点要填秒数。') from None
        end = None if end in (None, '') else float(end)
        duration = (self.result or {}).get('duration_s')
        if start < 0 or (duration is not None and start >= duration): raise JobError(f'起点要在 0 到 {duration:g} 秒之间。')
        if end is not None and (end <= start or (duration is not None and end > duration)): raise JobError(f'终点要大于起点，且不超过 {duration:g} 秒。')
        before = self.detail
        self._metrics(start, end)
        self._attach_metrics()
        with self.lock: self.detail = before                                    # the page's line about the job is not about the recalculation
        return {'ok': True}

    def _transcode(self, videos):
        """H.264 copies of the three videos in ``videos/web``, so the page can play them; the originals stay.
        The three are encoded at the same time."""
        if not self.ffmpeg: return
        try:
            encoders = subprocess.run([self.ffmpeg, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError): return
        if 'libx264' not in encoders:
            self.note('这个 ffmpeg 不能编码 H.264，页面里只提供原文件的下载。'); return
        (videos / 'web').mkdir(exist_ok=True)
        running = []
        for name in VIDEOS.values():
            if not (videos / name).is_file(): continue
            process = subprocess.Popen([self.ffmpeg, '-y', '-loglevel', 'error', '-i', str(videos / name), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(videos / 'web' / name)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
            with self.lock: self.processes.add(process)
            running.append((name, process))
        try:
            for name, process in running:
                while True:                                        # asked again and again, so that cancelling is noticed
                    try: _, error = process.communicate(timeout=.5); break
                    except subprocess.TimeoutExpired:
                        if self.cancelled: raise JobError('已取消。')
                if process.returncode:
                    (videos / 'web' / name).unlink(missing_ok=True); self.note(f'{name} 转码失败，页面里不能直接播放：{error.strip()[-200:]}')
        finally:
            for name, process in running:
                if process.poll() is None: end_process(process)
            with self.lock: self.processes.difference_update(process for name, process in running)

    def _videos(self, videos):
        summary = json.loads((videos / 'presentation_summary.json').read_text(encoding='utf8')) if (videos / 'presentation_summary.json').is_file() else {}
        validation_summary = videos / 'validation' / 'overlay_summary.json'
        if validation_summary.is_file():
            summary['validation'] = json.loads(validation_summary.read_text(encoding='utf8'))
        object_summary = videos / 'objects' / 'object_video_summary.json'
        if object_summary.is_file():
            summary['objects'] = json.loads(object_summary.read_text(encoding='utf8'))
        out = []
        for key, name in VIDEOS.items():
            path = videos / name
            if not path.is_file(): continue
            stills = self._stills(videos, key)
            size = summary.get(key, {}).get('size_px'); frames = summary.get(key, {}).get('output_frames')
            out.append({'key': key, 'name': name, 'url': f'/api/offline/video/{key}', 'still': f'/api/offline/still/{key}' if stills else None,
                        'playable': (videos / 'web' / name).is_file(), 'bytes': path.stat().st_size,
                        'size': [int(v) for v in size] if size else None, 'seconds': round(frames / 30, 1) if frames else None})
        return out

    def _stills(self, videos, key):
        if key == 'objects': return sorted((videos / 'objects').glob('preview_objects_*s.jpg'))
        return sorted((videos / 'validation').glob('preview_*s.jpg') if key == 'validation'
                      else videos.glob(f'preview_{key}_*.jpg'))

    def paths(self, key):
        """Original, browser copy and a representative still of a rendered video."""
        videos = self.output / 'videos' if self.output else None
        if videos is None or key not in VIDEOS: return None
        stills = self._stills(videos, key)
        return (videos / VIDEOS[key] if (videos / VIDEOS[key]).is_file() else None, videos / 'web' / VIDEOS[key],
                stills[min(1, len(stills) - 1)] if stills else None)

    def snapshot(self):
        with self.lock:
            manifest = next((m for m in self.manifest_list if self.manifest is not None and m['path'] == self.manifest), None)
            return {'state': self.state, 'recording': self.recording.name if self.recording else None, 'source': self.source,
                    'output': self.output.name if self.output else None, 'method': self.method, 'probe': self.probe,
                    'stages': list(self.progress), 'detail': self.detail, 'needs': self.needs, 'result': self.result, 'error': self.error,
                    'objects_state': self.objects_state,
                    'manifest': manifest['label'] if manifest else None, 'log': self.lines[::-1][:30]}
