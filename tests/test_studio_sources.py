"""The pieces under the console's capture: handing frames between threads, choosing a camera's format,
a recorded stream played back as a camera."""
import queue
import time
from pathlib import Path

import pytest

from eyetrack.studio.live.hub import Frame, Hub
from eyetrack.studio.live.sources import ReplaySource, best_mode, describe_cameras, eye_mode, ffmpeg_command, ffmpeg_path


def test_hub_hands_every_frame_to_every_subscriber_and_drops_the_oldest_when_one_falls_behind():
    hub = Hub(2); slow = hub.subscribe(); fast = hub.subscribe(capacity=100)
    for n in range(5): hub.publish(Frame(b'frame', n, n))
    assert [fast.get_nowait().seq for _ in range(5)] == [0, 1, 2, 3, 4]           # a deep queue keeps everything
    assert [slow.get_nowait().seq, slow.get_nowait().seq] == [3, 4]               # a short one keeps the newest
    hub.unsubscribe(slow); assert hub.count() == 1
    hub.publish(Frame(b'late', 9, 9)); hub.unsubscribe(slow)                      # unsubscribing twice is harmless
    assert hub.count() == 1


def format_(size, fps, codec='mjpeg'):
    return {'codec': codec, 'size': list(size), 'fps': [fps, fps]}


def test_the_scene_camera_gives_its_largest_picture_and_the_eye_camera_its_fastest():
    formats = [format_((1280, 720), 30), format_((1920, 1080), 30), format_((320, 240), 120), format_((640, 480), 30, 'yuyv422')]
    assert best_mode(formats) == {'size': [1920, 1080], 'fps': 30.}
    assert eye_mode(formats) == {'size': [320, 240], 'fps': 120.}                 # 120 frames a second marks the eye camera
    assert eye_mode(formats[:2]) == best_mode(formats[:2])                        # nothing that fast: the largest it has
    assert best_mode([format_((640, 480), 30, 'yuyv422')]) is None                # no MJPEG: not usable here


def test_cameras_are_listed_with_a_guessed_role_and_short_format_lines(monkeypatch):
    monkeypatch.setattr('eyetrack.studio.live.sources.usb_ids', lambda: {'HBVCAM Camera': '0BDA:5510'})
    cameras = [{'name': 'USB Camera', 'formats': [format_((320, 240), 120), format_((640, 480), 30)]},
               {'name': 'HBVCAM Camera', 'formats': [format_((1920, 1080), 30)]},
               {'name': 'Other', 'formats': [format_((1280, 720), 30)]}]
    by_name = {c['name']: c for c in describe_cameras(cameras)}
    assert by_name['HBVCAM Camera']['role'] == 'scene' and by_name['HBVCAM Camera']['usb'] == '0BDA:5510'
    assert by_name['USB Camera']['role'] == 'eye' and by_name['USB Camera']['mode'] == {'size': [320, 240], 'fps': 120.}
    assert by_name['Other']['role'] == ''                                           # both roles are taken: nothing says which it is
    assert by_name['USB Camera']['modes'] == ['320×240 MJPEG 120 帧/秒', '640×480 MJPEG 30 帧/秒']
    unknown = [{'name': 'Cam A', 'formats': [format_((1920, 1080), 30)]}, {'name': 'Cam B', 'formats': [format_((640, 480), 60)]}]
    roles = {c['name']: c['role'] for c in describe_cameras(unknown)}
    assert roles == {'Cam A': 'scene', 'Cam B': 'eye'}                             # names unknown: the bigger picture is the scene camera
    alone = describe_cameras([{'name': 'Integrated Camera', 'formats': [format_((1280, 720), 30)]}])
    assert alone[0]['role'] == 'scene'


def test_the_camera_is_asked_for_mjpeg_by_several_spellings():
    command = ffmpeg_command('ffmpeg.exe', 'USB Camera', (320, 240), 120., ('-c:v', 'mjpeg'))
    assert command[command.index('-i') + 1] == 'video=USB Camera' and '-nostdin' in command
    assert command[command.index('-video_size') + 1] == '320x240' and command[command.index('-framerate') + 1] == '120'
    assert command[-5:] == ['-c:v', 'copy', '-f', 'mjpeg', 'pipe:1']              # the JPEGs pass through untouched


def test_ffmpeg_is_found_or_the_message_says_what_to_do(monkeypatch, tmp_path):
    assert Path(ffmpeg_path()).is_file()
    monkeypatch.setattr('shutil.which', lambda name: None)
    monkeypatch.setitem(__import__('sys').modules, 'imageio_ffmpeg', None)         # not importable either
    monkeypatch.setattr(Path, 'is_file', lambda self: False)                       # and no file anywhere
    with pytest.raises(FileNotFoundError, match='ffmpeg'):
        ffmpeg_path(str(tmp_path / 'missing.exe'))


def test_a_recording_is_played_back_at_its_own_pace_and_starts_over(tmp_path):
    from eyetrack.studio.live.synthetic import write_recording
    recording = write_recording(tmp_path / 'recording', hold_s=.08, gap_s=.02, prepare_s=.1, task_s=.3, scene_size=(160, 90), scene_fps=10., eye_fps=20.)
    replay = ReplaySource(recording, 'eye.mjpeg', 'eye-frames.csv')
    assert len(replay.items) > 10 and len(replay.items) % 2 == 0                  # 20 eye frames for every 10 scene frames
    frames = replay.frames.subscribe(); replay.start()
    try:
        deadline = time.perf_counter() + 4.; seen = []
        while len(seen) < len(replay.items) + 20 and time.perf_counter() < deadline:   # longer than the recording: it starts over
            seen.append(frames.get(timeout=3))
        assert replay.rate() > 5. and all(frame.data[:2] == b'\xff\xd8' for frame in seen)
        assert [frame.seq for frame in seen] == list(range(1, len(seen) + 1))
        gaps = [(b.t_us - a.t_us) / 1e6 for a, b in zip(seen, seen[1:])]          # about 20 frames a second, as recorded
        assert .02 < sum(gaps) / len(gaps) < .12
    finally:
        replay.stop()
    while True:                                                                     # what was buffered arrives; then nothing more
        try: frames.get(timeout=1)
        except queue.Empty: break
    with pytest.raises(queue.Empty): frames.get_nowait()


def test_every_indexed_frame_comes_out_with_its_arrival_time(tmp_path):
    (tmp_path / 'eye.mjpeg').write_bytes(b'\xff\xd8\xff\xd9')
    (tmp_path / 'eye-frames.csv').write_text('frame,offset_bytes,size_bytes,host_batch_us,camera_pts_ticks\n1,0,4,1000,-1\n', encoding='utf8')
    replay = ReplaySource(tmp_path, 'eye.mjpeg', 'eye-frames.csv')
    frames = replay.frames.subscribe(); replay.start(); frame = frames.get(timeout=3); replay.stop()
    assert frame.data == b'\xff\xd8\xff\xd9' and frame.seq == 1 and frame.t_us > 1_000_000_000_000_000
