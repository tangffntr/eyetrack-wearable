"""The detector's box decoding, the letterbox, the tracking, and the object video's marker — without a model
file, which is not part of the repository; the model is loaded only where one exists."""
import json
from pathlib import Path

import numpy as np
import pytest

from eyetrack.objects import (CLASSES, INPUT, PREPROCESS, blob, current, decode, iou, letterbox, make_room, nearest_sample,
                              settle_classes, stitch, track)


def output_with(anchors, classes=80):
    """A raw YOLO11 output tensor with chosen anchors: (cx, cy, w, h, class, score)."""
    out = np.zeros((1, 4 + classes, 8400), np.float32)
    for k, (cx, cy, w, h, class_id, score) in enumerate(anchors):
        out[0, 0, k] = cx; out[0, 1, k] = cy; out[0, 2, k] = w; out[0, 3, k] = h
        out[0, 4 + class_id, k] = score
    return out


def test_decoding_scales_the_boxes_back_and_picks_the_best_class():
    raw = output_with([(320, 320, 100, 80, 39, .9), (100, 100, 60, 60, 0, .4), (100, 100, 60, 60, 0, .3)])
    found = decode(raw, scale=1., left=0, top=0, conf=.35)
    assert [CLASSES.index(box['class']) for box in found] == [39, 0]           # the .3 twin is suppressed by NMS
    assert found[0]['xyxy'] == [270.0, 280.0, 370.0, 360.0] and found[0]['conf'] == pytest.approx(.9, abs=1e-6)
    assert not decode(output_with([], classes=80), 1., 0, 0, .35)


def test_a_box_inside_another_of_the_same_class_is_kept_for_now():
    """Left as it is on purpose: the usual NMS only merges boxes that overlap by half of their joint area, so a
    box lying inside another of the same class survives."""
    phone = CLASSES.index('cell phone')
    raw = output_with([(320, 300, 300, 160, phone, .8), (320, 300, 150, 120, phone, .7)])
    found = decode(raw, scale=1., left=0, top=0, conf=.35)
    assert [box['conf'] for box in found] == pytest.approx([.8, .7]) and found[1]['xyxy'] == [245.0, 240.0, 395.0, 360.0]


def test_the_network_input_is_rgb_from_0_to_1():
    """Ultralytics' own predictor divides the picture by 255 before the network; the exported ONNX graph does
    not. Until 2026-12-16 the program fed 0–255, and the network called almost everything on a desk "cell
    phone" with a confidence near 1 (656 of 754 boxes on the card recording)."""
    canvas = np.zeros((INPUT, INPUT, 3), np.uint8)
    canvas[0, 0] = (10, 20, 230); canvas[300, 300] = (255, 255, 255)
    made = blob(canvas)
    assert made.shape == (1, 3, INPUT, INPUT) and made.dtype == np.float32
    assert made.min() == 0 and made.max() == pytest.approx(1.)
    assert made[0, 0, 0, 0] == pytest.approx(230 / 255, abs=1e-5) and made[0, 2, 0, 0] == pytest.approx(10 / 255, abs=1e-5)
    assert made[0, 1, 300, 300] == pytest.approx(1.)


def test_a_box_running_past_the_picture_is_cut_off_and_one_outside_is_dropped():
    raw = output_with([(600, 320, 200, 100, 63, .9), (100, 100, 60, 60, 0, .8), (700, 700, 60, 60, 0, .7)])
    found = decode(raw, scale=1., left=0, top=0, conf=.35, size=(640, 640))
    assert len(found) == 2
    assert found[0]['xyxy'] == [500.0, 270.0, 640.0, 370.0] and found[0]['clipped'] == 1       # the right edge is the picture's
    assert found[1]['xyxy'] == [70.0, 70.0, 130.0, 130.0] and 'clipped' not in found[1]


def test_a_track_keeps_its_class_when_the_detector_renames_it_for_a_sample():
    cup = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    bowl = {'class': 'bowl', 'conf': .6, 'xyxy': [100., 100., 300., 300.]}       # the same thing, called a bowl once
    line = [cup] * 2 + [bowl] + [cup] * 5
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n, box in enumerate(line)]
    tracked = settle_classes(track(samples))
    boxes = [b for sample in tracked[2:] for b in sample['boxes']]
    assert len({b['id'] for b in boxes}) == 1 and {b['class'] for b in boxes} == {'cup'}
    assert boxes[0]['votes'] == {'cup': 7, 'bowl': 1}                                 # how often the detector disagreed
    plain = [{'frame': n, 't': n * .1, 'boxes': [dict(cup)]} for n in range(4)]
    assert all('votes' not in b for sample in settle_classes(track(plain)) for b in sample['boxes'])


def test_a_track_does_not_move_onto_another_kind_of_object():
    cup = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    book = {'class': 'book', 'conf': .8, 'xyxy': [180., 100., 380., 300.]}       # overlaps the cup's last place by 43 %
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(cup)]} for n in range(4)]
    samples += [{'frame': n, 't': n * .1, 'boxes': [dict(book)]} for n in range(4, 8)]
    ids = {b['id'] for sample in track(samples) for b in sample['boxes']}
    assert len(ids) == 2                                                             # the book is another object, not the cup renamed


def test_the_nearest_detection_sample_and_whether_detections_are_current(tmp_path):
    times = [0., .1, .2, .3]
    assert nearest_sample(times, .05) == 1 and nearest_sample(times, .049) == 0     # as near: the later one
    assert nearest_sample(times, -.5) == 0 and nearest_sample(times, 9.) == 3 and nearest_sample([], 1.) is None
    assert not current(tmp_path)                                                     # nothing there
    (tmp_path / 'detections_summary.json').write_text(json.dumps({'sample_step': 3}), encoding='utf8')
    assert not current(tmp_path)                                                     # made before the input was divided by 255
    (tmp_path / 'detections_summary.json').write_text(json.dumps({'preprocess': 1}), encoding='utf8')
    assert not current(tmp_path)
    (tmp_path / 'detections_summary.json').write_text(json.dumps({'preprocess': PREPROCESS}), encoding='utf8')
    assert current(tmp_path)


def test_old_detections_are_put_aside_and_untouched_folders_are_left_alone(tmp_path):
    """A folder with detections made before the input was divided by 255 (their summary has no ``preprocess``
    number) is put aside so that it is detected again; anything else that is there already is an error."""
    from eyetrack.objects import make_room
    assert make_room(tmp_path / 'new') is None
    folder = tmp_path / 'objects'; folder.mkdir()
    with pytest.raises(FileExistsError): make_room(folder)                             # something that is no detection result
    (folder / 'detections_summary.json').write_text(json.dumps({'sample_step': 3}), encoding='utf8')
    (folder / 'detections.jsonl').write_text('', encoding='utf8')
    said = make_room(folder)
    assert said and '预处理1' in said and not folder.exists()
    assert [p.name for p in tmp_path.iterdir()] == ['objects-旧版检测结果-预处理1']          # kept, under a name of its own
    (tmp_path / 'objects-旧版检测结果-预处理1' / 'detections_summary.json').write_text(json.dumps({'preprocess': PREPROCESS}), encoding='utf8')
    assert current(tmp_path / 'objects-旧版检测结果-预处理1')
    folder.mkdir(); (folder / 'detections_summary.json').write_text(json.dumps({'preprocess': PREPROCESS}), encoding='utf8')
    with pytest.raises(FileExistsError): make_room(folder)                             # made this way: left alone


def test_on_real_frames_the_boxes_are_objects_and_not_nearly_all_cell_phones():
    """Needs the model file and the card recording, neither of which is in the repository: the check the review
    of 2026-12-15 asked for. With the input not divided by 255, 87 % of the boxes on such frames were "cell
    phone" at a mean confidence of 0.98."""
    import cv2
    from eyetrack.objects import _detect_one
    from eyetrack.recording import read_index, read_jpeg
    root = Path(__file__).resolve().parents[1]
    model, recording = root / 'models' / 'yolo11n.onnx', root / 'recordings' / 'UVC-dual-1796533539296'
    if not model.is_file() or not recording.is_dir(): pytest.skip('the model file or the recording is not on this computer')
    threads = cv2.getNumThreads()
    scenes = read_index(recording / 'environment-frames.csv')
    found = []
    try:
        with (recording / 'environment.mjpeg').open('rb') as stream:
            for n in range(0, len(scenes), max(1, len(scenes) // 8)):
                record = scenes[n]
                _, boxes, _ = _detect_one((record, read_jpeg(stream, record), str(model), .35, 40., 12))
                found += boxes
    finally: cv2.setNumThreads(threads)
    assert found and sum(box['class'] == 'cell phone' for box in found) / len(found) < .3
    assert sum(box['conf'] for box in found) / len(found) < .95
    assert all(0 <= box['xyxy'][0] < box['xyxy'][2] <= 1920 and 0 <= box['xyxy'][1] < box['xyxy'][3] <= 1080 for box in found)


def test_the_letterbox_centres_the_picture_and_decoding_undoes_it():
    image = np.zeros((1080, 1920, 3), np.uint8)
    canvas, scale, left, top = letterbox(image)
    assert canvas.shape == (INPUT, INPUT, 3) and scale == pytest.approx(1 / 3) and top == 140 and left == 0
    raw = output_with([(320, 320, 300, 240, 62, .9)])                          # in the 640 picture
    box = decode(raw, scale, left, top, .35)[0]
    assert box['xyxy'] == [pytest.approx((320 - 150) * 3, rel=.01), pytest.approx((320 - 140 - 120) * 3, rel=.01),
                           pytest.approx((320 + 150) * 3, rel=.01), pytest.approx((320 - 140 + 120) * 3, rel=.01)]


def test_boxes_must_survive_three_consecutive_samples():
    box = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(2)]      # only two samples: too short
    assert all(sample['boxes'] == [] for sample in track(samples))
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(4)]
    tracked = track(samples)
    assert [sample['boxes'] for sample in tracked] == [[], [], [tracked[2]['boxes'][0]], [tracked[3]['boxes'][0]]]
    assert tracked[2]['boxes'][0]['id'] == tracked[3]['boxes'][0]['id']


def test_a_track_that_is_not_seen_stops_being_drawn():
    box = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(4)]
    samples += [{'frame': n, 't': n * .1, 'boxes': []} for n in (4, 5)]
    tracked = track(samples)
    assert tracked[4]['boxes'] == [] and tracked[5]['boxes'] == []        # no stale boxes while the object is missing


def test_a_track_survives_a_short_gap_and_two_objects_stay_apart():
    box = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(4)]
    samples += [{'frame': 4, 't': .4, 'boxes': []}, {'frame': 5, 't': .5, 'boxes': []}]
    samples += [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(6, 9)]
    tracked = track(samples)
    ids = [sample['boxes'][0]['id'] for sample in tracked if sample['boxes']]
    assert ids == [ids[0]] * len(ids)                                          # the gap of two samples does not split it
    two = [{'frame': 0, 't': 0., 'boxes': [{'class': 'cup', 'conf': .8, 'xyxy': [0., 0., 200., 200.]},
                                           {'class': 'book', 'conf': .7, 'xyxy': [400., 0., 600., 200.]}]} for _ in range(4)]
    tracked = track(two)
    assert {sample['boxes'][0]['id'] for sample in tracked[2:]} != {sample['boxes'][1]['id'] for sample in tracked[2:]}


def test_boxes_are_shifted_with_the_scene_before_matching():
    moving = [{'class': 'cup', 'conf': .8, 'xyxy': [100. + n * 30., 100., 300. + n * 30., 300.]} for n in range(5)]
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n, box in enumerate(moving)]
    tracked = track(samples)
    ids = [sample['boxes'][0]['id'] for sample in tracked[2:]]
    assert ids == [ids[0]] * len(ids)                                          # one object that glides across the picture


def test_a_box_that_stops_overlapping_is_matched_by_its_centre():
    jumping = [{'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 200., 200.]},
               {'class': 'cup', 'conf': .8, 'xyxy': [180., 100., 280., 200.]},     # only 20 px overlap left: 44 % of the box
               {'class': 'cup', 'conf': .8, 'xyxy': [260., 100., 360., 200.]}]     # no overlap with the last one at all
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n, box in enumerate(jumping)]
    tracked = track(samples)
    ids = [sample['boxes'][0]['id'] for sample in tracked[2:]]
    assert ids == [ids[0]] * len(ids)                                          # the 80 px hop keeps the identity


def test_a_broken_chain_is_stitched_back_together():
    box = {'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in range(4)]
    samples += [{'frame': n, 't': n * .1, 'boxes': []} for n in (4, 5)]        # the object is lost for two samples
    samples += [{'frame': n, 't': n * .1, 'boxes': [dict(box)]} for n in (6, 7, 8)]
    tracked = stitch(track(samples))
    ids = [sample['boxes'][0]['id'] for sample in tracked if sample['boxes']]
    assert len(set(ids)) == 1                                                  # one object, one identity, across the gap
    other = {'class': 'cup', 'conf': .8, 'xyxy': [1000., 100., 1200., 300.]}   # the same class somewhere else: not stitched
    lines = ([{'class': 'cup', 'conf': .8, 'xyxy': [100., 100., 300., 300.]}] * 3) + [None] * 2 \
        + ([{'class': 'cup', 'conf': .8, 'xyxy': [1000., 100., 1200., 300.]}] * 3)
    samples = [{'frame': n, 't': n * .1, 'boxes': [dict(box)] if box else []} for n, box in enumerate(lines)]
    tracked = stitch(track(samples))
    ids = [sample['boxes'][0]['id'] for sample in tracked if sample['boxes']]
    assert len(set(ids)) == 2


def test_iou():
    assert iou([0., 0., 10., 10.], [0., 0., 10., 10.]) == 1.
    assert iou([0., 0., 10., 10.], [10., 0., 20., 10.]) == 0.
    assert iou([0., 0., 10., 10.], [5., 0., 15., 10.]) == pytest.approx(1 / 3)


def test_the_video_marker_draws_in_both_styles():
    import cv2
    from eyetrack.objects import _marker
    image = np.zeros((720, 1280, 3), np.uint8)
    colour = _marker(image, (640., 360.), 'mapped_in_support', np.array([2 / 3, 2 / 3]))
    assert colour == (0, 230, 255) and image[240 - 17, 427].max() > 0          # something was drawn around the point
    colour = _marker(image, (640., 360.), 'extrapolated', np.array([2 / 3, 2 / 3]))
    assert colour == (0, 140, 255)


def test_the_object_video_names_its_lines_in_chinese_and_leaves_the_picture_alone():
    """The text under the picture is Chinese; the names on the boxes (English class, number) are not this
    function's and stay as the detector gives them."""
    from eyetrack.objects import _caption, video_caption
    assert video_caption(45, 3, 1) == ('目标检测 + 注视点（用来核对检测器）',
                                        '绿框：检出的物体（细线 = 检测结果是 50 毫秒以前的）｜ 圆圈：注视点（虚线 = 外推）',
                                        't=1.50 秒 ｜ 画出 3 个框（其中 1 个是细线）')
    assert video_caption(0, 0, 0)[2] == 't=0.00 秒 ｜ 画出 0 个框'
    frame = np.zeros((844, 1280, 3), np.uint8)
    _caption(frame, 0, 2, 0)
    assert not frame[:720].any() and not frame[818:].any()      # the picture, and the band below the third line, are not touched
