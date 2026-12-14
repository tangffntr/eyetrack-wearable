"""The detector's box decoding, the letterbox, the tracking, and the object video's marker — without a model
file, which is not part of the repository; the model is loaded only where one exists."""
import numpy as np
import pytest

from eyetrack.objects import CLASSES, INPUT, decode, iou, letterbox, stitch, track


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
    """Known, and left as it is on purpose (see NMS_IOU in objects.py): a box lying inside another of the same class
    survives, because the usual NMS only merges boxes that overlap by half of their joint area."""
    phone = CLASSES.index('cell phone')
    raw = output_with([(320, 300, 300, 160, phone, .8), (320, 300, 150, 120, phone, .7)])
    found = decode(raw, scale=1., left=0, top=0, conf=.35)
    assert [box['conf'] for box in found] == pytest.approx([.8, .7]) and found[1]['xyxy'] == [245.0, 240.0, 395.0, 360.0]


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
