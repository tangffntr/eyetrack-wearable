import time
from pathlib import Path

import pytest

from eyetrack.recording import read_index
from eyetrack.studio.live.jpeg import JpegSplitter, host_time_us

ROOT = Path(__file__).resolve().parents[1]


def recording(name):
    folder = ROOT / name
    if not folder.is_dir():
        pytest.skip(f'{name} is not on this machine')
    return folder, read_index(folder / 'eye-frames.csv')


def test_whole_file_and_small_chunks_give_the_indexed_frames():
    folder, index = recording('UVC-dual-1796533539296')
    data = (folder / 'eye.mjpeg').read_bytes()
    expected = [data[r.offset_bytes:r.offset_bytes + r.size_bytes] for r in index]
    splitter = JpegSplitter(); frames = []
    for i in range(0, len(data), 64 * 1024):
        frames += splitter.feed(data[i:i + 64 * 1024])
    assert frames == expected and not splitter.buffer
    end = index[400].offset_bytes + index[400].size_bytes          # the same frames, a few bytes at a time
    for chunk in (7, 1):
        splitter = JpegSplitter(); frames = []
        for i in range(0, end, chunk):
            frames += splitter.feed(data[i:i + chunk])
        assert frames == expected[:401]
    scene = read_index(folder / 'environment-frames.csv')        # 1080p frames end with a fill byte before EOI
    data = (folder / 'environment.mjpeg').read_bytes()[:scene[30].offset_bytes + scene[30].size_bytes]
    frames = []
    for i in range(0, len(data), 64 * 1024):
        frames += splitter.feed(data[i:i + 64 * 1024])
    assert frames == [data[r.offset_bytes:r.offset_bytes + r.size_bytes] for r in scene[:31]]


def test_garbage_between_frames_is_dropped_and_a_thumbnail_is_not_a_frame_end():
    splitter = JpegSplitter()
    thumb = b'\xff\xd8' + b'\x00' * 30 + b'\xff\xd9'
    # An application segment holding the thumbnail, then a scan in which 0xFF is always followed by 0x00 or a restart marker.
    app = b'\xff\xe1' + (2 + len(thumb)).to_bytes(2, 'big') + thumb
    scan = b'\x12\x34\xff\x00\xab\xff\xd0\xcd\xff\x00\x11'
    frame = b'\xff\xd8' + b'\xff\xdb' + (2).to_bytes(2, 'big') + app + b'\xff\xda' + (2).to_bytes(2, 'big') + scan
    padded = frame + b'\xff\xff\xd9'                               # a fill byte before the end marker is part of the frame
    plain = frame + b'\xff\xd9'
    assert splitter.feed(b'junk\xff\x00' + padded[:5]) == []
    assert splitter.feed(padded[5:-1]) == []                       # cut between the last fill byte and the end marker
    assert splitter.feed(b'\xd9trailing') == [padded]
    assert splitter.feed(b'\xff') == []
    assert splitter.feed(b'\xd8' + plain[2:] + plain) == [plain, plain]


def test_broken_stream_resets_after_too_much_data():
    from eyetrack.studio.live import jpeg
    splitter = JpegSplitter(); jpeg.MAX_BUFFER = 1000
    try:
        assert splitter.feed(b'\xff\xd8' + b'\xff\xda' + b'\x00\x02' + b'\x00' * 5000) == []
        assert not splitter.buffer
    finally:
        jpeg.MAX_BUFFER = 64 << 20


def test_host_time_is_in_microseconds_and_increases():
    a = host_time_us(); b = host_time_us()
    assert 1.6e15 < a < 2.2e15                 # some time between 2020 and 2040
    assert b >= a and b - a < 100000
