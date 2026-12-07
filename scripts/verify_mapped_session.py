"""Verify mapped outputs of one recording and draw eye positions against the calibration support."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from eyetrack.apply_calibration import DRAWN, HEIGHT, WIDTH
from eyetrack.cli import digest, dump_json
from eyetrack.mapping import predict
from eyetrack.recording import write_image
from eyetrack.scene_demo import nearest_index

VIDEOS = ('calibrated_scene_overlay.mp4', 'real_scene_overlay.mp4', 'transferred_calibration_overlay.mp4')
DRAWN_STATUSES = ('mapped_in_support', 'extrapolated')


def decode(path):
    cap = cv2.VideoCapture(str(path)); count = 0
    while True:
        ok, image = cap.read()
        if not ok: break
        assert image.shape == (HEIGHT, WIDTH, 3), f'{path.name}: unexpected frame size {image.shape}'
        count += 1
    cap.release()
    return count


def stats(values):
    v = np.asarray(values, float)
    return {'n': len(v), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max())} if len(v) else {'n': 0}


def read_rows(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def unfiltered_windows(mapped, eye, targets, model):
    """Error of every detector-valid sample in each dwell window; no robust outlier removal."""
    scene_times = [r['host_batch_us'] for r in targets]; scale = np.asarray(model['output_scale']); first = int(eye[0]['host_batch_us'])
    rows = []
    for c in json.loads((mapped / 'correspondences.json').read_text()):
        errors = []
        for row in eye:
            if not c['window_start_us'] <= int(row['host_batch_us']) <= c['window_end_us'] or row['status_2d'] != 'valid': continue
            target = targets[nearest_index(scene_times, int(row['host_batch_us']))]
            if not target['target_valid'] or abs(target['host_batch_us'] - int(row['host_batch_us'])) > 20000: continue
            predicted = predict(model, [[float(row['pupil_x_px']), float(row['pupil_y_px'])]])[0] * scale
            errors.append(float(np.linalg.norm(predicted - target['target_scene'])))
        rows.append({'target_id': c['target_id'], 'role': c['role'], 'used_for_fit': c['role'] == 'fit' and c['target_id'] in model['fit_target_ids'],
                     'window_seconds': [(c['window_start_us'] - first) / 1e6, (c['window_end_us'] - first) / 1e6],
                     'window_frames': c['total_window_frames'], 'detector_valid_frames': c['valid_frames'], 'paired_frames': len(errors),
                     'error_px': stats(errors), 'eye_spread_p05_p95_px': c['eye_spread_p05_p95_px']})
    return rows


def group_summary(rows):
    return {'eye_samples': len(rows), 'mapping_status': dict(Counter(g['mapping_status'] for e, g in rows)),
            'model_spread_px': {status: stats([float(g['model_spread_px']) for e, g in rows if g['mapping_status'] == status and g['model_spread_px'] != ''])
                                for status in DRAWN_STATUSES}}


def figure(path, mapped, groups, clip_name):
    correspondences = json.loads((mapped / 'correspondences.json').read_text()); model = json.loads((mapped / 'mapping.json').read_text())
    fitted = [c for c in correspondences if c['role'] == 'fit' and c['target_id'] in model['fit_target_ids']]
    points = np.array([c['eye_median'] for c in fitted])
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2); closed = np.vstack([hull, hull[0]])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.fill(closed[:, 0], closed[:, 1], alpha=.12, color='tab:green', label=f'calibration support ({len(points)} fit points)')
    for name, color, label in (('on a calibration target', 'tab:gray', 'while a slide target was shown'),
                               ('no target on screen', 'tab:brown', 'while no target was on screen')):
        valid = [(e, g) for e, g in groups.get(name, []) if e['status_2d'] == 'valid']
        for status, marker in (('mapped_in_support', 'o'), ('extrapolated', 'x')):
            selected = [(float(e['pupil_x_px']), float(e['pupil_y_px'])) for e, g in valid if g['mapping_status'] == status]
            if selected:
                ax.scatter(*zip(*selected), s = 5, alpha = .3, color = color, marker = marker, label = f'{label}, {status}')
    clip = [(e, g) for e, g in groups.get(clip_name, []) if e['status_2d'] == 'valid']
    if clip:
        ax.scatter([float(e['pupil_x_px']) for e, g in clip], [float(e['pupil_y_px']) for e, g in clip], s = 16, alpha = .95, color = 'tab:orange', label = 'real-scene clip')
    ax.scatter(points[:, 0], points[:, 1], s = 70, color = 'tab:green', edgecolor = 'black', zorder = 3, label = 'calibration point medians')
    for c in fitted: ax.annotate(c['target_id'], (c['eye_median'][0], c['eye_median'][1]), xytext = (5, -11), textcoords = 'offset points', fontsize = 9)
    ax.set(xlabel = 'Pupil x (eye pixels)', ylabel = 'Pupil y (eye pixels, increasing downward)',
           title = 'Eye positions against the calibration support')
    ax.grid(alpha = .2); ax.legend(fontsize = 8, loc = 'lower right'); fig.tight_layout(); fig.savefig(path, dpi = 150); plt.close(fig)


def contact_sheet(video, destination):
    """One frame every half second of a rendered clip, for review without playback."""
    cap = cv2.VideoCapture(str(video)); tiles = []; index = 0
    while True:
        ok, image = cap.read()
        if not ok: break
        if index % 15 == 0: tiles.append(cv2.resize(image, (416, 274)))
        index += 1
    cap.release()
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    write_image(destination, np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))


def run(root, args):
    mapped = root / args.mapped; scene = root / args.scene if args.scene else None; destination = scene or mapped
    report = json.loads((mapped / 'report.json').read_text(encoding='utf8'))
    assert all(digest(root / path) == value for path, value in report['sources'].items()), 'source files changed since fitting'
    eye = read_rows(root / args.eye_results / 'samples.csv'); gaze = read_rows(mapped / 'gaze_samples.csv')
    assert len(eye) == len(gaze) and [r['frame'] for r in eye] == [r['eye_frame'] for r in gaze]
    assert not any(r['error'] for r in eye)
    videos = {}
    for folder in (mapped, scene):
        for name in VIDEOS:
            if folder and (folder / name).exists(): videos[folder / name] = read_rows(folder / 'scene_associations.csv')
    for video, assoc in videos.items():
        assert decode(video) == len(assoc), f'{video.name}: decoded frames differ from association rows'
        for row in assoc:
            value = gaze[int(row['eye_frame']) - 1]
            assert value['eye_frame'] == row['eye_frame']
            if row['status'] in DRAWN:
                assert 0 <= float(row['x_scene_px']) < 1920 and 0 <= float(row['y_scene_px']) < 1080 and row['status'] == value['mapping_status']
                assert abs(float(row['x_scene_px']) - float(value['x_scene_px'])) < 1e-9 and abs(float(row['y_scene_px']) - float(value['y_scene_px'])) < 1e-9
    model = json.loads((mapped / 'mapping.json').read_text())
    targets = [json.loads(line) for line in (root / args.recovery / 'scene_targets.jsonl').open(encoding='utf8')]
    assert len(targets) == report['scene_frames']
    windows = unfiltered_windows(mapped, eye, targets, model); dump_json(destination / 'unfiltered_window_evaluation.json', windows)
    scene_times = [r['host_batch_us'] for r in targets]
    pairs = list(zip(eye, gaze))
    groups = {'on a calibration target': [], 'no target on screen': []}
    for e, g in pairs:
        groups['on a calibration target' if targets[nearest_index(scene_times, int(e['host_batch_us']))]['target_valid'] else 'no target on screen'].append((e, g))
    clip_name = None
    if scene and (scene / 'real_scene_overlay.mp4').exists():
        assoc = videos[scene / 'real_scene_overlay.mp4']
        lo, hi = int(assoc[0]['scene_host_batch_us']), int(assoc[-1]['scene_host_batch_us'])
        clip_name = f"real-scene clip {targets[0]['time_s'] + (lo - scene_times[0]) / 1e6:.1f}-{targets[0]['time_s'] + (hi - scene_times[0]) / 1e6:.2f}s"
        groups[clip_name] = [(e, g) for e, g in pairs if lo <= int(e['host_batch_us']) <= hi]
        contact_sheet(scene / 'real_scene_overlay.mp4', scene / 'clip_contact.jpg')
        max_delta_ms = max(abs(int(r['host_delta_us'])) for r in assoc) / 1000
    else:
        max_delta_ms = None
    figure(destination / 'eye_support_comparison.png', mapped, groups, clip_name)
    verification = {'recording': args.recording, 'eye_frames': len(eye), 'scene_frames': len(targets), 'eye_processing_errors': 0, 'source_hashes_unchanged': True,
                    'videos': {str(video.relative_to(root)): {'decoded_frames': len(assoc), 'status_counts': dict(Counter(r['status'] for r in assoc))} for video, assoc in videos.items()},
                    'groups': {name: group_summary(rows) for name, rows in groups.items()},
                    'max_clip_host_pair_difference_ms': max_delta_ms,
                    'host_pair_note': 'reception-time difference of nearest eye sample; not exposure synchronization'}
    dump_json(destination / 'verification.json', verification)
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    print('UNFILTERED WINDOWS:', [{k: r[k] for k in ('target_id', 'role', 'used_for_fit', 'paired_frames', 'error_px')} for r in windows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', required=True)
    parser.add_argument('--eye-results', required=True)
    parser.add_argument('--recovery', required=True)
    parser.add_argument('--mapped', required=True)
    parser.add_argument('--scene', help='folder holding the time-range clip, if one was rendered')
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    run(root, args)


if __name__ == '__main__':
    main()
