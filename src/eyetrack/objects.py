"""Object detection over a recording's scene frames, and the annotated video.

    python -m eyetrack.objects detect --recording R --output DIR [--sample-step 3] [--conf 0.35] [--model PATH]
    python -m eyetrack.objects video --recording R --eye-results E --mapping M --detections DIR --output DIR
        [--start S] [--end T]

``detect`` runs a YOLO11 ONNX model through OpenCV's DNN module (no extra Python dependency) over every
``sample-step``-th scene frame — about ten frames a second — and writes ``detections.jsonl``: one line per
sampled frame with the tracked boxes in scene pixels. Boxes must survive three consecutive samples before
they are kept, which removes the one-frame mistakes. A tracked object keeps one class: the class most of its
boxes had. ``detections_summary.json`` says how the pictures were prepared for the network (``preprocess``);
:func:`current` tells whether a folder's detections were made the way this version makes them.
``video`` draws the detections and the gaze point of the fitted mapping over the recording
(05_目标检测叠加视频.mp4), for looking at what the detector found; it is written for the system player,
its captions are English.

The model is ``models/yolo11n.onnx`` (Ultralytics YOLO11n, AGPL-3.0); it is not part of the repository —
see ``models/README.md``. Classes are the 80 COCO classes; every class is kept by default.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .apply_calibration import DRAWN, WIDTH, SCENE_HEIGHT, HEIGHT, TEXT_X, load_eye_samples, map_eye_samples, support_hull
from .cli import dump_json, digest
from .parallel import _end_with_parent, allow_pool, pipelined, worker_count
from .recording import read_index, read_jpeg, write_image
from .zh import Captions

MODEL_NAME = 'yolo11n.onnx'
INPUT = 640
# Ultralytics' own predictor divides the picture by 255 before it goes into the network; the exported ONNX graph
# does not. Fed 0–255 instead (until 2026-12-16) the network called almost everything on a desk "cell phone",
# with a confidence near 1 — on the card recording 656 of 754 boxes.
INPUT_SCALE = 1. / 255
PREPROCESS = 2           # how the pictures were prepared for the network; detections_summary.json carries it, so
                         # that results made the old way (1: not divided by 255) are recognised and not used
PERSIST = 3              # a box must be seen in this many consecutive samples before it counts
GAP_SAMPLES = 10         # a track may miss this many samples (about a second) and stay the same object
IOU_MATCH = .25
DEFAULT_CONF = .35       # measured on the two recordings with the right input: at .25 the whole tablet comes out
                         # as "cell phone" and classes that are not in the room appear (kite, bird, motorcycle);
                         # at .45 real objects at the edge of the picture are lost (a bottle at .33)
NMS_IOU = .5             # same-class boxes that overlap by more than half are merged
MAX_DET = 12             # at most this many boxes per sampled frame, the most confident ones first
CROSS_IOU = .5           # a track takes a box of another class only while that box still covers it this much (the
                         # detector renaming an object); it never moves onto another class by its centre
MATCH_US = 50_000        # a detection sample stands for the gaze samples at most this far from it in time
TTL_US = 150_000         # in the video a box is still drawn at this age, thinner; older ones are not drawn
CLASSES = ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
           'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
           'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
           'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
           'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
           'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
           'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
           'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
           'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
           'teddy bear', 'hair drier', 'toothbrush')
THREADS_EACH = 3         # OpenCV threads inside every worker process: 4 processes × 3 threads was fastest here
VIDEO_NAME = '05_目标检测叠加视频.mp4'      # the boxes drawn over the recording, with the gaze point
GREEN = (90, 200, 90)     # the colour of the boxes

# ---- the network in a worker process

_NET = None
_SETTINGS = None


def _settings(model, threads):
    global _SETTINGS
    if _SETTINGS is None:
        cv2.setNumThreads(threads)
        _SETTINGS = (cv2.dnn.readNetFromONNX(str(model)), threads)
    return _SETTINGS


def letterbox(image, size=INPUT):
    """The picture centred on a square canvas of ``size``, the way the model was trained to see it."""
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = round((size - new_width) / 2 - .1), round((size - new_height) / 2 - .1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, left, top


def decode(output, scale, left, top, conf, max_det=MAX_DET, size=None):
    """YOLO11's raw output (1, 84, N) into boxes of the original picture. Each anchor keeps its best class.
    ``size`` is the picture's (width, height): a box that runs past the edge of the picture is cut off there
    and marked ``clipped``; one that lies outside it is dropped."""
    out = output[0].T
    boxes = out[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    best = out[:, 4:].argmax(1)
    value = out[:, 4:][np.arange(len(out)), best]
    index = np.flatnonzero(value >= conf)
    if not len(index): return []
    picked = [list(map(float, boxes[i])) for i in index]
    offset = float(boxes[:, 2].max() + boxes[:, 3].max()) + 1.
    for n, i in enumerate(index): picked[n][0] += int(best[i]) * offset       # classes pushed apart: NMS stays inside one class
    keep = cv2.dnn.NMSBoxes(picked, [float(value[i]) for i in index], conf, NMS_IOU)
    found = []
    for k in np.asarray(keep).reshape(-1):
        i = int(index[int(k)]); class_id = int(best[i]); x0, y0, w, h = boxes[i]
        xyxy = [(x0 - left) / scale, (y0 - top) / scale, (x0 + w - left) / scale, (y0 + h - top) / scale]
        box = {'class': CLASSES[class_id] if class_id < len(CLASSES) else str(class_id),
               'conf': float(value[i]), 'xyxy': [round(v, 1) for v in xyxy]}
        if size:
            cut = [max(0., min(xyxy[0], size[0])), max(0., min(xyxy[1], size[1])),
                   max(0., min(xyxy[2], size[0])), max(0., min(xyxy[3], size[1]))]
            if cut[2] - cut[0] < 1 or cut[3] - cut[1] < 1: continue           # outside the picture
            box['xyxy'] = [round(v, 1) for v in cut]
            if box['xyxy'] != [round(v, 1) for v in xyxy]: box['clipped'] = 1
        found.append(box)
    found.sort(key=lambda box: -box['conf'])
    return found[:max_det]


def blob(canvas):
    """The picture the way the network was trained to see it: RGB, every value from 0 to 1, on a square canvas."""
    return cv2.dnn.blobFromImage(canvas, INPUT_SCALE, (INPUT, INPUT), (0, 0, 0), swapRB=True, crop=False)


def _detect_one(item):
    """One sampled frame in a worker process: picture in, boxes out (before any temporal filtering)."""
    record, data, model, conf, minimum, max_det = item
    net, threads = _settings(model, THREADS_EACH)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f'Cannot decode scene {record.frame}')
    canvas, scale, left, top = letterbox(image)
    net.setInput(blob(canvas))
    began = time.perf_counter()
    found = decode(net.forward(), scale, left, top, conf, max_det, (image.shape[1], image.shape[0]))
    return record.frame, found, (time.perf_counter() - began) * 1000


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x1 - x0) * max(0., y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1]); area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.


def track(samples, gap_samples=GAP_SAMPLES, iou_match=IOU_MATCH):
    """Give every box an identity across the sampled frames (实施方案 7.3).

    Between two samples the picture may have moved as a whole (the head turned), so before matching, the
    boxes of the later sample are shifted by the median motion of a first greedy match. Matching is then
    in passes: a track takes the box of its own class that still overlaps it; what is left may take a box
    of another class only while that box still covers it (``CROSS_IOU`` — the detector renaming the same
    object, which happens: a keyboard comes out as a cell phone for a sample); and what is still left is
    matched by how far its centre moved, again only within its class. So an identity never drifts from one
    kind of object onto another. A track that is not seen for ``gap_samples`` samples ends; an identity
    needs ``PERSIST`` consecutive samples before it is kept, and short-lived tracks are dropped afterwards.

    A track keeps a vote for every class it was given, and is known by the class most of its boxes had so
    far: it does not change its name with every sample. When the detector gave it more than one class,
    its boxes carry the votes (``votes``); :func:`settle_classes` settles them at the end.
    """
    active, next_id, out = [], 0, []
    for n, sample in enumerate(samples):
        boxes = sample['boxes']
        shift = np.zeros(2)
        if active and boxes:
            pairs = []
            for track_item in active:
                best, best_iou = None, iou_match * .4
                for k, box in enumerate(boxes):
                    overlap = iou(track_item['xyxy'], box['xyxy'])
                    if overlap > best_iou: best, best_iou = k, overlap
                if best is not None: pairs.append((track_item, boxes[best]))
            if len(pairs) >= 2:
                shifts = np.asarray([[b['xyxy'][0] - a['xyxy'][0], b['xyxy'][1] - a['xyxy'][1]] for a, b in pairs])
                shift = np.median(shifts, 0)
        for track_item in active: track_item['moved'] = [track_item['xyxy'][0] + shift[0], track_item['xyxy'][1] + shift[1],
                                                         track_item['xyxy'][2] + shift[0], track_item['xyxy'][3] + shift[1]]
        claimed = set()

        def take(track_item, k):
            claimed.add(k)
            box = boxes[k]
            track_item['xyxy'] = box['xyxy']; track_item['conf'] = box['conf']
            track_item['votes'][box['class']] += 1                     # a tie keeps the class it had so far
            track_item['class'] = track_item['votes'].most_common(1)[0][0]
            track_item['hits'] += 1; track_item['misses'] = 0; track_item['last_sample'] = n
        for track_item in active:                                          # pass one: the box of its own class that still overlaps
            best, best_iou = None, iou_match
            for k, box in enumerate(boxes):
                if k in claimed or box['class'] != track_item['class']: continue
                overlap = iou(track_item['moved'], box['xyxy'])
                if overlap > best_iou: best, best_iou = k, overlap
            if best is not None: take(track_item, best)
        for track_item in active:                                          # pass two: renamed for a sample, but still the same place
            if track_item['last_sample'] == n: continue
            best, best_iou = None, CROSS_IOU
            for k, box in enumerate(boxes):
                if k in claimed or box['class'] == track_item['class']: continue
                overlap = iou(track_item['moved'], box['xyxy'])
                if overlap > best_iou: best, best_iou = k, overlap
            if best is not None: take(track_item, best)
        for track_item in active:                                          # pass three: the centre did not move far
            if track_item['last_sample'] == n: continue
            x0, y0, x1, y1 = track_item['moved']; reach = .6 * math.hypot(x1 - x0, y1 - y0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            best, best_dist = None, reach
            for k, box in enumerate(boxes):
                if k in claimed or box['class'] != track_item['class']: continue
                bx0, by0, bx1, by1 = box['xyxy']
                distance = math.hypot((bx0 + bx1) / 2 - cx, (by0 + by1) / 2 - cy)
                if distance < best_dist: best, best_dist = k, distance
            if best is not None: take(track_item, best)
        for k, box in enumerate(boxes):
            if k in claimed: continue
            active.append({'id': next_id, 'xyxy': box['xyxy'], 'conf': box['conf'], 'class': box['class'],
                           'votes': Counter({box['class']: 1}), 'hits': 1, 'misses': 0, 'first_sample': n, 'last_sample': n})
            next_id += 1
        for track_item in active: track_item['misses'] += 0 if track_item['last_sample'] == n else 1
        kept = [t for t in active if t['misses'] <= gap_samples]
        # 只有这一帧刚被看到的已确认轨迹才进输出；旧框每行重复输出会让一帧里堆满过时的框，
        # 断开的空档由 stitch() 把前后两段接回来。
        confirmed = [t for t in kept if t['hits'] >= PERSIST and t['last_sample'] == n]
        line = []
        for t in sorted(confirmed, key=lambda t: -t['conf']):
            item = {'id': t['id'], 'class': t['class'], 'conf': round(t['conf'], 3), 'xyxy': [round(v, 1) for v in t['xyxy']]}
            if len(t['votes']) > 1: item['votes'] = dict(t['votes'])   # the detector disagreed on this one: say how often
            line.append(item)
        out.append({'frame': sample['frame'], 't': sample['t'], 'boxes': line})
        active = kept
    return out


def settle_classes(tracked):
    """One identity, one class, from its first sample to its last: the class most of its boxes had over the
    whole track (``stitch`` runs first, so chains that belong together are counted together). A track that
    got more than one class keeps the votes on its boxes, the same total on each."""
    votes = {}
    for sample in tracked:
        for box in sample['boxes']:
            mine = votes.setdefault(box['id'], Counter())
            for name, count in (box.get('votes') or {}).items(): mine[name] = max(mine[name], count)
            mine[box['class']] = max(mine[box['class']], 1)
    for sample in tracked:
        for box in sample['boxes']:
            mine = votes[box['id']]
            box['class'] = mine.most_common(1)[0][0]
            if len(mine) > 1: box['votes'] = dict(mine)
            else: box.pop('votes', None)
    return tracked


def nearest_sample(times, t):
    """The index in ``times`` (sorted) of the sample nearest to ``t`` — the later one when two are as near —
    or None when there is no sample. The metrics and the video both take their boxes from the sample this
    picks, so they judge the same gaze moment by the same boxes."""
    if not times: return None
    j = bisect_right(times, t)
    if j == 0: return 0
    if j >= len(times): return len(times) - 1
    return j if times[j] - t <= t - times[j - 1] else j - 1


def current(detections_dir):
    """Whether the detections in ``detections_dir`` were made the way this version of the program makes them
    (``preprocess`` in detections_summary.json is this version's). Results made before the input was divided
    by 255 look like detections and are not: they must not be used."""
    try: summary = json.loads((Path(detections_dir) / 'detections_summary.json').read_text(encoding='utf8'))
    except (OSError, ValueError): return False
    return summary.get('preprocess') == PREPROCESS


def stitch(tracked, max_gap=3):
    """Stitch track chains that the sample-to-sample matching could not hold together.

    The per-sample matching loses an identity when the head turns fast between two samples; the same
    physical object then continues under a new id a sample or two later, at nearly the same place. When a
    track ``B`` starts within ``max_gap`` samples of where a track ``A`` ended, is the same class, and its
    box at B's first sample is close to A's box at A's last sample, B joins A's identity. The sample lines
    keep their boxes; only the ids change.
    """
    chains = {}                                      # id -> {sample index: box}
    for n, sample in enumerate(tracked):
        for box in sample['boxes']:
            chains.setdefault(box['id'], {})[n] = box
    order = sorted(chains, key=lambda i: min(chains[i]))
    ids = {i: i for i in order}                      # id -> the id of the chain it now belongs to
    def root(i):
        while ids[i] != i: i = ids[i]
        return i
    for b in order:
        first = min(chains[b])
        best, best_gap = None, max_gap + 1
        for a in order:
            if root(a) == root(b) or min(chains[a]) >= first: continue
            last = max(chains[a]); gap = first - last
            if not (0 <= gap <= max_gap): continue
            box_a, box_b = chains[a][last], chains[b][first]
            if box_a['class'] != box_b['class']: continue
            ax, ay = (box_a['xyxy'][0] + box_a['xyxy'][2]) / 2, (box_a['xyxy'][1] + box_a['xyxy'][3]) / 2
            bx, by = (box_b['xyxy'][0] + box_b['xyxy'][2]) / 2, (box_b['xyxy'][1] + box_b['xyxy'][3]) / 2
            reach = .6 * math.hypot(box_a['xyxy'][2] - box_a['xyxy'][0], box_a['xyxy'][3] - box_a['xyxy'][1]) + 60.
            distance = math.hypot(bx - ax, by - ay)
            if distance <= reach and gap < best_gap: best, best_gap = a, gap
        if best is not None: ids[b] = root(best)
    for sample in tracked:
        for box in sample['boxes']: box['id'] = root(box['id'])
    return tracked


def make_room(output):
    """``output`` is about to receive detections. A folder that already holds detections made this way is
    left alone (an error says so), and so is one with no detections summary in it; one that holds detections
    made the old way is put aside under a new name, and the line to say so is returned (None when the
    folder was free)."""
    if not output.exists(): return None
    summary_path = output / 'detections_summary.json'
    old = json.loads(summary_path.read_text(encoding='utf8')) if summary_path.is_file() else {}
    made = old.get('preprocess', 1) if old else None             # a summary without the number is the first version
    if made == PREPROCESS or made is None:
        raise FileExistsError(f'{output} 已经有东西，不覆盖。换一个输出文件夹，或先把旧的挪走。')
    aside = output.with_name(f'{output.name}-旧版检测结果-预处理{made}')
    while aside.exists(): aside = aside.with_name(aside.name + '-')
    output.rename(aside)
    return f'这个文件夹里的检测结果来自旧版的预处理（第 {made} 版），不能用；已挪到 {aside.name}，重新检测。'


def detect(recording, output, model, *, sample_step=3, conf=DEFAULT_CONF, minimum=40., max_det=MAX_DET):
    """Detection over the sampled scene frames; detections.jsonl and a small summary go into ``output``.
    A folder that already holds detections made this way is left alone (an error says so); one made the
    old way is put aside under a new name and detected again (:func:`make_room`)."""
    recording, output = Path(recording), Path(output)
    if not Path(model).is_file():
        raise ValueError(f'没有找到检测模型 {model}。models 文件夹里要有 {MODEL_NAME}（见 models/README.md），或者用 --model 指定别的地方。')
    scenes = read_index(recording / 'environment-frames.csv')
    scenes_dict = {record.frame: record for record in scenes}
    origin = scenes[0].host_batch_us
    picks = list(range(0, len(scenes), sample_step))
    said = make_room(output)
    if said: print(said, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    samples, times, forward = [], [], []
    with (recording / 'environment.mjpeg').open('rb') as stream:
        def items():
            for n in picks:
                record = scenes[n]
                yield record, read_jpeg(stream, record), str(Path(model)), conf, minimum, max_det
        for number, (frame, found, elapsed) in enumerate(pipelined(items(), _detect_one, worker_count()), 1):
            kept = [box for box in found if box['xyxy'][2] - box['xyxy'][0] >= minimum and box['xyxy'][3] - box['xyxy'][1] >= minimum]
            forward.append(elapsed)
            samples.append({'frame': frame, 't': (scenes_dict[frame].host_batch_us - origin) / 1e6, 'boxes': kept})
            if number % 20 == 0 or number == len(picks):
                print(f'progress objects {number} {len(picks)}', flush=True)
    tracked = settle_classes(stitch(track(samples)))
    with (output / 'detections.jsonl').open('w', encoding='utf8') as f:
        for sample in tracked:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    ids = {box['id'] for sample in tracked for box in sample['boxes']}
    renamed = {box['id'] for sample in tracked for box in sample['boxes'] if box.get('votes')}
    summary = {'model': str(model), 'model_sha256': digest(Path(model)), 'classes': len(CLASSES),
               'preprocess': PREPROCESS,
               'input': f'RGB, 0–1 (divided by 255), letterbox {INPUT}, centred, filled with 114',
               'opencv': cv2.__version__, 'threads_each': THREADS_EACH, 'workers': worker_count(),
               'sample_step': sample_step, 'conf': conf, 'nms_iou': NMS_IOU, 'min_box_px': minimum, 'max_det': max_det,
               'persist_samples': PERSIST, 'gap_samples': GAP_SAMPLES,
               'class_rule': 'one class per identity: the class most of its boxes had; boxes carry the votes when the detector disagreed',
               'match_us': MATCH_US, 'frames_sampled': len(samples),
               'forward_ms_median': round(float(np.median(forward)), 1) if forward else None,
               'step_seconds': round((scenes[picks[1]].host_batch_us - scenes[picks[0]].host_batch_us) / 1e6, 3) if len(picks) > 1 else None,
               'tracks_confirmed': len(ids), 'tracks_renamed_by_detector': len(renamed), 'seconds': round(time.perf_counter() - began, 1),
               'note': 'boxes are scene pixels of this recording; ids are only meaningful within this file'}
    dump_json(output / 'detections_summary.json', summary)
    print(json.dumps({'output': str(output), 'samples': len(samples), 'tracks': len(ids)}, ensure_ascii=False))


# ---- the annotated video

def _marker(image, xy, status, preview_scale):
    """The gaze point: a filled amber circle inside the calibration's support, a dashed orange ring outside."""
    xy = tuple(np.round(np.asarray(xy) * preview_scale).astype(int))
    colour = (0, 230, 255) if status == 'mapped_in_support' else (0, 140, 255)
    if status == 'extrapolated':
        for start in range(0, 360, 60): cv2.ellipse(image, xy, (17, 17), 0, start, start + 35, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.ellipse(image, xy, (17, 17), 0, start, start + 35, colour, 2, cv2.LINE_AA)
    else:
        cv2.circle(image, xy, 17, (0, 0, 0), 5, cv2.LINE_AA); cv2.circle(image, xy, 17, colour, 2, cv2.LINE_AA)
    cv2.circle(image, xy, 3, colour, -1, cv2.LINE_AA)
    return colour


def _box(image, box, scale, thin=False):
    """One detected object: its rectangle, and its class and number on a filled strip, so that the name
    stays readable over anything that is behind it. The strip sits above the box, or inside its top edge
    when the box touches the top of the picture. ``thin``: the box comes from a detection more than
    ``MATCH_US`` old, so it is drawn with a thin line."""
    x0, y0, x1, y1 = [int(round(v * scale[k % 2])) for k, v in enumerate(box['xyxy'])]
    cv2.rectangle(image, (x0, y0), (x1, y1), GREEN, 1 if thin else 2, cv2.LINE_AA)
    text = f"{box['class']} #{box['id']}"
    (width, height), base = cv2.getTextSize(text, 0, .55, 1)
    left = max(0, min(x0, image.shape[1] - width - 6))
    top = y0 - height - base - 6
    if top < 0: top = y0 + 2
    cv2.rectangle(image, (left, top), (left + width + 5, top + height + base + 5), GREEN, -1)
    cv2.putText(image, text, (left + 2, top + height + 3), 0, .55, (0, 0, 0), 1, cv2.LINE_AA)


def video_caption(i, drawn, thin):
    """The three lines under the picture of the object video, in Chinese. The names on the boxes stay
    as the detector gives them: the English class and the object's number."""
    shown = f'画出 {drawn} 个框' + (f'（其中 {thin} 个是细线）' if thin else '')
    return ('目标检测 + 注视点（用来核对检测器）',
            f'绿框：检出的物体（细线 = 检测结果是 {MATCH_US // 1000} 毫秒以前的）｜ 圆圈：注视点（虚线 = 外推）',
            f't={i / 30.:.2f} 秒 ｜ {shown}')


def _caption(frame, i, drawn, thin):
    """The three lines of :func:`video_caption` in the band under the picture; the picture itself is not touched."""
    title, legend, line = video_caption(i, drawn, thin)
    c = Captions(frame)
    c.text(title, (TEXT_X, SCENE_HEIGHT + 10), 19, (240, 240, 240), bold=True)
    c.text(legend, (TEXT_X, SCENE_HEIGHT + 40), 17, GREEN)
    c.text(line, (TEXT_X, SCENE_HEIGHT + 70), 17, (220, 220, 220))
    c.close()


def video(recording, eye_run, mapping_path, detections_dir, output, *, start_s=None, end_s=None):
    """目标检测叠加视频（05）：把识别出的物体框出来（类别和编号），加上注视点，画在整段录像上，供核对检测的效果。"""
    recording, output = Path(recording), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = json.loads(Path(mapping_path).read_text(encoding='utf8'))
    correspondences = json.loads((Path(mapping_path).parent / 'correspondences.json').read_text(encoding='utf8'))
    hull = support_hull(model, correspondences)
    eye, eyes = load_eye_samples(recording, eye_run)
    scenes = read_index(recording / 'environment-frames.csv')
    mapped, _ = map_eye_samples(model, hull, eye, output / 'gaze_samples.csv')
    origin = scenes[0].host_batch_us
    scene_times = [s.host_batch_us for s in scenes]; eye_times = [int(r['host_batch_us']) for r in eye]
    detections = [json.loads(line) for line in (Path(detections_dir) / 'detections.jsonl').open(encoding='utf8')]
    det_times = [d['t'] * 1e6 + origin for d in detections]
    scale = np.array([WIDTH / model['output_scale'][0], SCENE_HEIGHT / model['output_scale'][1]])
    count = int((scene_times[-1] - scene_times[0]) / 1e6 * 30.) + 1
    writer = cv2.VideoWriter(str(output / VIDEO_NAME), cv2.VideoWriter_fourcc(*'mp4v'), 30., (WIDTH, HEIGHT))
    if not writer.isOpened(): raise RuntimeError('Cannot encode the annotated video')
    previews = sorted({min(count - 1, int(count * f)) for f in (.2, .5, .7, .9)})
    counts = Counter(); drawn_boxes = 0; thin_boxes = 0
    try:
        with (recording / 'environment.mjpeg').open('rb') as stream:
            for i in range(count):
                moment = origin + int(i / 30. * 1e6)
                scene = scenes[bisect_right(scene_times, moment) - 1]
                data = read_jpeg(stream, scene)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                if image is None: raise ValueError(f'Cannot decode scene {scene.frame}')
                cached = cv2.resize(image, (WIDTH, SCENE_HEIGHT))
                # The boxes of the detection sample nearest in time, as the metrics take them; a box older than
                # MATCH_US is drawn thin, one older than TTL_US is not drawn at all.
                j = nearest_sample(det_times, moment)
                age = abs(moment - det_times[j]) if j is not None else None
                boxes = detections[j]['boxes'] if age is not None and age <= TTL_US else []
                drawn = thin = 0
                for box in boxes:
                    stale = age > MATCH_US
                    _box(cached, box, scale, thin=stale)
                    drawn += 1; thin += stale
                drawn_boxes += drawn; thin_boxes += thin
                k = bisect_right(eye_times, moment) - 1
                if k >= 0:
                    row = mapped[k]
                    if abs(scene.host_batch_us - eye_times[k]) <= 20000 and row['mapping_status'] in DRAWN:
                        colour = _marker(cached, (row['x_scene_px'], row['y_scene_px']), row['mapping_status'], scale)
                        counts[row['mapping_status']] += 1
                    else: counts['time_uncertain'] += 1
                else: counts['before_first_sample'] += 1
                frame = np.full((HEIGHT, WIDTH, 3), (18, 18, 18), np.uint8)
                frame[:SCENE_HEIGHT] = cached
                _caption(frame, i, drawn, thin)
                writer.write(frame)
                if i % 30 == 0 or i + 1 == count: print(f'progress objects-video {i + 1} {count}', flush=True)
                if i in previews: write_image(output / f'preview_objects_{i // 30:02d}s.jpg', frame, 92)
    finally:
        writer.release()
    dump_json(output / 'object_video_summary.json', {
        'video': VIDEO_NAME, 'output_frames': count, 'size_px': [WIDTH, HEIGHT],
        'range_seconds': [start_s, end_s], 'gaze_marker_frames': dict(counts), 'mean_boxes_per_frame': round(drawn_boxes / max(count, 1), 2),
        'thin_boxes': thin_boxes, 'detections': str(detections_dir),
        'note': 'boxes come from the detection sample nearest in time (about ten a second), as in the metrics; '
                'a box more than 50 ms old is drawn thin, one more than 150 ms old is not drawn'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('detect', help='detect and track objects on the sampled scene frames')
    one.add_argument('--recording', required=True)
    one.add_argument('--output', required=True)
    one.add_argument('--model', help=f'path of the ONNX model; default: models/{MODEL_NAME}')
    one.add_argument('--sample-step', type=int, default=3, help='every Nth scene frame (default 3, about ten a second)')
    one.add_argument('--conf', type=float, default=DEFAULT_CONF)
    one.add_argument('--min-box', type=float, default=40., help='boxes smaller than this many pixels on a side are dropped')
    one.add_argument('--max-det', type=int, default=MAX_DET, help='at most this many boxes per sampled frame, most confident first')
    two = commands.add_parser('video', help='draw the detections and the gaze point over the recording')
    two.add_argument('--recording', required=True)
    two.add_argument('--eye-results', required=True)
    two.add_argument('--mapping', required=True)
    two.add_argument('--detections', required=True)
    two.add_argument('--output', required=True)
    two.add_argument('--start', type=float)
    two.add_argument('--end', type=float)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    allow_pool(); _end_with_parent()
    if args.command == 'detect':
        detect(root / args.recording, root / args.output, args.model or root / 'models' / MODEL_NAME,
               sample_step=max(1, args.sample_step), conf=args.conf, minimum=args.min_box, max_det=args.max_det)
    else:
        video(root / args.recording, root / args.eye_results, root / args.mapping, root / args.detections,
              root / args.output, start_s=args.start, end_s=args.end)


if __name__ == '__main__':
    main()
