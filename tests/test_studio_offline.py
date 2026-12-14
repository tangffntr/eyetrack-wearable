"""Part 1 of the console on a recording made to a known plan: a recording in, three videos out; the questions the
program asks when the slide manifest is not at hand; cancelling; a zip arriving on a stream."""
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from eyetrack.parallel import worker_count
from eyetrack.studio.live.sources import ffmpeg_path
from eyetrack.studio.offline import SIDE_BY_SIDE
from eyetrack.studio.offline import JobError, OfflineJob, explain, extract_zip, find_recording, manifests, safe_name

ROOT = Path(__file__).resolve().parents[1]
FILES = ('eye.mjpeg', 'eye-frames.csv', 'environment.mjpeg', 'environment-frames.csv')
VIDEOS = ['01_二维瞳孔椭圆.mp4', '02_三维眼模型.mp4', '03_场景注视叠加.mp4']


def wait(job, limit=400):
    """Wait until the job is neither working nor waiting for an answer; the last snapshot tells what became of it.
    Along the way it is noted whether the calibration targets were looked for while the eye samples were still
    being found, and what the page showed then and just before the end."""
    began = time.perf_counter(); state = job.snapshot(); job.together = job.last = None
    while time.perf_counter() - began < limit and (job.busy() or state['state'] == 'working'):
        if job.together is None and '找屏幕上的目标' in (state['detail'] or '') and '瞳孔检测' in (state['detail'] or ''):
            job.together = state['detail']                                          # both stages said at once
        if job.busy(): job.last = state['detail']
        time.sleep(.2); state = job.snapshot()
    return state


def fingerprint(folder):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(Path(folder).iterdir())}


@pytest.fixture(scope='module')
def project(tmp_path_factory):
    """A project folder holding only what the offline commands read from it, and a recording made to the known plan."""
    root = tmp_path_factory.mktemp('console')
    (root / 'configs').mkdir(); shutil.copy(ROOT / 'configs' / 'eye_experiment.json', root / 'configs' / 'eye_experiment.json')
    (root / 'scripts').mkdir(); shutil.copy(ROOT / 'scripts' / 'detect_recorded_targets.py', root / 'scripts' / 'detect_recorded_targets.py')
    from eyetrack.studio.live.synthetic import write_recording
    recording = write_recording(root / 'recordings' / 'synthetic', task_s=1.2)
    return root, recording


def test_the_recording_folder_is_found_and_named(tmp_path):
    (tmp_path / 'UVC-dual-1').mkdir()
    for name in FILES: (tmp_path / 'UVC-dual-1' / name).write_bytes(b'x')
    assert find_recording(tmp_path / 'UVC-dual-1') == tmp_path / 'UVC-dual-1'
    assert find_recording(tmp_path) == tmp_path / 'UVC-dual-1'                  # the single folder below
    (tmp_path / 'UVC-dual-2').mkdir()
    for name in FILES: (tmp_path / 'UVC-dual-2' / name).write_bytes(b'x')
    assert find_recording(tmp_path) is None                                     # two below: it does not guess
    (tmp_path / 'UVC-dual-1' / 'eye.mjpeg').unlink()
    assert find_recording(tmp_path / 'UVC-dual-1') is None
    assert safe_name('UVC-dual-1796533539296.zip') == 'UVC-dual-1796533539296.zip'
    assert safe_name('录像 (1)') == '录像-1' and safe_name('///') == 'recording'


def test_a_bare_name_is_looked_for_in_the_recordings_folder_and_then_in_the_project_folder(tmp_path):
    job = OfflineJob(tmp_path)
    with pytest.raises(JobError, match='找不到这个路径'): job.open(folder='UVC-dual-1')
    here = tmp_path / 'UVC-dual-1'; here.mkdir()                           # only in the project folder: taken there
    for name in FILES: (here / name).write_bytes(b'x')
    job.open(folder='"UVC-dual-1"'); assert job.recording == here
    unpacked = tmp_path / 'recordings' / 'UVC-dual-1'; unpacked.mkdir(parents=True)     # also unpacked under recordings: that one
    for name in FILES: (unpacked / name).write_bytes(b'y')
    job.open(folder='UVC-dual-1'); assert job.recording == unpacked
    job.open(folder='recordings\\UVC-dual-1'); assert job.recording == unpacked       # a path with a folder in it is from the project folder


def test_a_zip_cannot_write_outside_its_folder(tmp_path):
    inside = tmp_path / 'in'; inside.mkdir()
    with zipfile.ZipFile(tmp_path / 'ok.zip', 'w') as archive:
        archive.writestr('recording/eye.mjpeg', b'frame'); archive.writestr('recording/eye-frames.csv', b'index')
    extract_zip(tmp_path / 'ok.zip', inside)
    assert (inside / 'recording' / 'eye.mjpeg').read_bytes() == b'frame'
    with zipfile.ZipFile(tmp_path / 'evil.zip', 'w') as archive: archive.writestr('../outside.txt', b'no')
    with pytest.raises(JobError, match='压缩包'):
        extract_zip(tmp_path / 'evil.zip', inside)
    assert not (tmp_path / 'outside.txt').exists()


def test_known_errors_are_said_in_chinese_and_other_lines_are_kept():
    said = explain('ValueError: Target plateau count 13 does not match expected 36; inspect target_segments.jpg before assigning roles')
    assert '13 个目标段' in said and '36 个目标' in said
    assert '举稳' in explain('ValueError: Only 3 stable fit dwells in the first phase; at least 6 are needed. Record again')
    assert '没有找到屏幕上的标定目标' in explain('ValueError: No target segment was found on a screen in the scene frames')
    assert explain('ValueError: something nobody has seen before') == 'ValueError: something nobody has seen before'


def test_every_slide_manifest_is_listed_with_its_target_count(tmp_path):
    target = {'kind': 'target', 'role': 'fit'}; prepare = {'kind': 'target', 'role': 'prepare_not_fit'}
    for name, slides in (('a', [target] * 9), ('b', [prepare] + [target] * 19), ('c', [])):
        (tmp_path / 'calibration' / name).mkdir(parents=True)
        (tmp_path / 'calibration' / name / 'target_manifest.json').write_text(json.dumps({'slides': slides}), encoding='utf8')
    assert [(m['label'], m['targets']) for m in manifests(tmp_path)] == [('calibration/a', 9), ('calibration/b', 19), ('calibration/c', 0)]


def test_a_zip_on_a_stream_is_unpacked_and_used(project):
    root, recording = project
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in FILES: archive.write(recording / name, f'{recording.name}/{name}')
    job = OfflineJob(root)
    job.open(name='phone recording.zip', stream=io.BytesIO(buffer.getvalue()))
    state = job.snapshot()
    assert state['state'] == 'idle' and state['recording'] == recording.name and 'recordings' in state['source']
    assert find_recording(root / 'recordings' / 'phone-recording') is not None
    with pytest.raises(JobError, match='已经存在'):
        job.open(name='phone recording.zip', stream=io.BytesIO(buffer.getvalue()))
    assert job.snapshot()['state'] == 'failed' and '已经存在' in job.snapshot()['error']


def test_recording_in_four_videos_out_with_the_questions_on_the_way(project):
    root, recording = project
    before = fingerprint(recording)
    plain = root / 'recordings' / 'plain'; plain.mkdir()                      # the same recording without its live_calibration.json
    for name in FILES: shutil.copy(recording / name, plain / name)
    before_plain = fingerprint(plain)
    for name, count in (('a', 5), ('b', 6)):                                   # two slide manifests, neither the one used
        (root / 'calibration' / name).mkdir(parents=True)
        (root / 'calibration' / name / 'target_manifest.json').write_text(json.dumps({'slides': [{'kind': 'target', 'role': 'fit'}] * count}), encoding='utf8')
    try: ffmpeg = ffmpeg_path()
    except FileNotFoundError: ffmpeg = None
    job = OfflineJob(root, ffmpeg=ffmpeg)
    with pytest.raises(JobError, match='请先选择录像'): job.analyze()
    job.open(folder=str(plain))
    job.analyze({'cal_mode': 'auto'})
    state = wait(job)
    if worker_count() >= SIDE_BY_SIDE:                     # the targets were looked for while the eye samples were still being found
        assert job.together and '找屏幕上的目标' in job.together and '瞳孔检测' in job.together, job.together
    else: assert job.together is None
    # 13 target segments were found; no manifest has 13 targets: the program asks. The targets were found
    # before the eye samples; while those were still coming, the page said both what was waited for and what was going on.
    assert state['state'] == 'needs_choice', state['error'] or state['detail']
    assert state['detail'] == '等你选择这份录像用的幻灯片清单。'
    if worker_count() >= SIDE_BY_SIDE:
        shown = (job.last or '').split(' ｜ ')               # the eye step may just have finished, or still be reporting
        assert '等你选择这份录像用的幻灯片清单。' in shown and len(shown) <= 2 and \
            all(part == '等你选择这份录像用的幻灯片清单。' or part.startswith('瞳孔检测和三维眼模型：') for part in shown), job.last
    assert state['needs']['kind'] == 'manifest' and '13 个目标段' in state['needs']['message']
    assert [o['label'] for o in state['needs']['options']] == ['calibration/a', 'calibration/b'] and state['stages'][:2] == [1, 1]
    job.answer(str(root / 'calibration' / 'a' / 'target_manifest.json'))
    state = wait(job)
    assert state['state'] == 'needs_choice' and '对不上' in state['needs']['message'], state     # asked again, with the reason
    assert state['stages'][:2] == [1, 1] and state['needs']['options'][1]['label'] == 'calibration/b'
    job.answer(str(root / 'calibration' / 'b' / 'target_manifest.json'))
    assert wait(job)['state'] == 'needs_choice'
    # the manifest the recording was made with arrives in the folder: asking again lists it, and nothing already done is done again
    right = root / 'calibration' / 'right'; right.mkdir()
    shutil.copy(recording / 'live_calibration.json', right / 'target_manifest.json')
    job.analyze({'cal_mode': 'auto'})
    state = wait(job)
    assert state['state'] == 'needs_choice' and 'calibration/right' in [o['label'] for o in state['needs']['options']]
    job.answer(str(right / 'target_manifest.json'))
    state = wait(job)
    assert state['state'] == 'ready', state['error']
    assert state['method'] == 'slides' and state['stages'] == [1, 1, 1, 1, 1, None] and state['manifest'] == 'calibration/right'
    assert state['objects_state'] == 'no_model'                             # this project has no models\yolo11n.onnx: detection was skipped, and said so
    assert any('没有找到检测模型' in line for line in state['log'])
    calibration = state['result']['calibration']
    assert calibration['method_zh'] == '幻灯片标定' and calibration['fit_points'] == 9 and calibration['held_out'] is not None
    assert calibration['in_sample'] < 15 and calibration['cross_validated'] < 20 and calibration['held_out'] < 20, calibration
    assert 19 < state['result']['duration_s'] < 22 and 18.5 < state['result']['gaze_start'] < 19.7 and state['result']['videos'] is None
    # the metrics came with their dashboard and their Excel workbook
    metrics = state['result']['metrics']
    assert metrics['fixations'] >= 1 and metrics['excel'] is True and (job.output / 'metrics' / '数据大屏.html').is_file()
    assert metrics['range'][0] == state['result']['gaze_start']                    # for the suggested task segment, as the dashboard says
    assert metrics['range'][1] >= state['result']['duration_s'] - .1                # ... through the last eye frame of the recording
    assert metrics['objects'] is None                                            # no detection ran: no object counts
    workbook_path, download_name = job.excel()
    assert workbook_path == job.output / 'metrics' / '眼动数据.xlsx' and download_name == f'眼动数据-{job.recording.name}.xlsx'
    from test_xlsx import read
    book = read(workbook_path)
    assert list(book)[:3] == ['说明', '指标汇总', '逐帧数据'] and '目标兴趣' not in book      # no detection ran: no object sheets
    saved = json.loads((job.output / 'metrics' / 'summary.json').read_text(encoding='utf8'))
    assert len(book['逐帧数据'][0]) == saved['quality']['eye_frames'] + 2                  # one row per eye frame of the task segment
    with pytest.raises(JobError, match='还没有可以导出的 Excel'): OfflineJob(root).excel()  # nothing analysed in that job
    with pytest.raises(JobError): job.render(-1, None)
    with pytest.raises(JobError): job.render(1, .5)
    start = state['result']['gaze_start']
    job.render(start, None)
    state = wait(job)
    assert state['state'] == 'done', state['error']
    videos = state['result']['videos']
    assert [v['name'] for v in videos] == VIDEOS + ['04_标定验证叠加视频.mp4']
    assert state['result']['validation_warning'] is None
    assert '没有生成目标检测叠加视频' in state['result']['object_warning'] and '检测模型' in state['result']['object_warning']   # why the fifth video is missing
    for video in videos:
        original, web, still = job.paths(video['key'])
        assert original.is_file() and still.is_file() and video['bytes'] == original.stat().st_size
        assert video['url'] == f'/api/offline/video/{video["key"]}' and video['still'] == f'/api/offline/still/{video["key"]}'
        assert video['playable'] is web.is_file() and (web.is_file() or ffmpeg is None)
    assert [v['seconds'] for v in videos][:2] == pytest.approx([20.4, 20.4], abs=.2)
    assert videos[3]['seconds'] == pytest.approx(20.4, abs=.2)
    assert videos[2]['seconds'] == pytest.approx(20.4 - start, abs=.2)            # the bubble video is the task segment only
    for name in ('session.json', 'eye/samples.csv', 'mapping/mapping.json', 'mapping/accuracy_zh.json', 'mapping/准确度报告.md', 'videos/presentation_summary.json'):
        assert (job.output / name).is_file(), name
    assert fingerprint(recording) == before and fingerprint(plain) == before_plain   # recordings are only read
    job.render(start, None, validation=False)                                 # rendering again replaces the earlier set
    state = wait(job)
    assert state['state'] == 'done' and len(state['result']['videos']) == 3
    web = job.output / 'videos' / 'web'
    assert len(os.listdir(web)) == 3 if ffmpeg else not web.exists()


def test_cancelling_stops_the_running_command(project):
    root, recording = project
    job = OfflineJob(root)
    job.open(folder=str(recording))
    job.analyze({'cal_mode': 'card'})                                          # a card calibration of a slide recording: marker frames are looked for
    began = time.perf_counter()
    while '识别标定卡片' not in (job.snapshot()['detail'] or '') and time.perf_counter() - began < 400: time.sleep(.2)
    time.sleep(1); job.cancel()
    state = wait(job, limit=60)
    assert state['state'] == 'failed' and state['error'] == '已取消。', state['error']
    assert not job.processes and not job.busy()
    job.cancel()                                                               # nothing running: nothing happens
    assert job.snapshot()['state'] == 'failed'


def test_the_two_messages_of_a_card_calibration_that_cannot_be_fitted():
    # The phases were stated ("阶段分界" filled in): too few stable dwells before the first break.
    said = explain('ValueError: Only 3 stable fit dwells in the first phase; at least 6 are needed (5 of 9 dwells are stable in any phase; breaks forced at 61 s). See dwell_overview.jpg')
    assert '只有 3 个' in said and '阶段分界' in said and '重新录一次' in said
    # Nothing stated: too few stable dwells anywhere, and the question is to record again.
    said = explain('ValueError: Only 3 of the 10 dwells are stable; at least 6 are needed. See dwell_overview.jpg')
    assert '10 个停留段' in said and '只有 3 个' in said and '重新录' in said


def test_the_figures_say_when_the_card_was_fitted_as_one_phase(tmp_path):
    job = OfflineJob(tmp_path)
    (tmp_path / 'mapping').mkdir()
    summary = {'in_sample': {'dwells': 10, 'center_error_px': {'median_px': 21.2}}, 'cross_validated': {'center_error_px': {'median_px': 36.8}},
               'held_out': {'dwells': 0, 'far_from_fit_dwells': 0, 'near_px': 80.}}
    (tmp_path / 'mapping' / 'accuracy_summary.json').write_text(json.dumps(summary), encoding='utf8')
    job._set(mapping=tmp_path / 'mapping')
    assert job._figures()['note'].startswith('这次录制没有走第二阶段的独立检验')
    (tmp_path / 'mapping' / 'report.json').write_text(json.dumps({'phase_breaks': 'one phase: too few stable dwells in the first stretch of card presence, so every dwell was fitted'}), encoding='utf8')
    figures = job._figures()
    assert figures['note'].startswith('这次录像里卡片没有按阶段拿开') and figures['fit_points'] == 10 and figures['held_out'] is None


def test_the_target_records_are_the_same_whatever_number_of_processes_looked(project):
    root, recording = project
    made = []
    for workers in (1, 3):
        output = root / f'targets{workers}'
        done = subprocess.run([sys.executable, str(root / 'scripts' / 'detect_recorded_targets.py'), '--recording', str(recording), '--output', str(output)],
                              cwd=root, capture_output=True, text=True, encoding='utf8', errors='replace', env={**os.environ, 'EYETRACK_WORKERS': str(workers), 'PYTHONUTF8': '1'})
        assert done.returncode == 0, done.stderr[-800:]
        made.append(output)
    for name in ('scene_targets.jsonl', 'segments.json', 'scene_index_audit.json', 'target_segments.jpg'):
        assert (made[0] / name).read_bytes() == (made[1] / name).read_bytes(), name
