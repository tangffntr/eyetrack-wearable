"""Inspect all scene frames of a recording and segment actual on-screen target plateaus."""
import argparse
import json
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from eyetrack.cli import dump_json
from eyetrack.parallel import frames, pipelined, worker_count
from eyetrack.recording import read_index, read_jpeg, audit_index, write_image
from eyetrack.scene_targets import recorded_target


def run(root, recording, output, workers=None):
    source = root / recording
    output.mkdir(parents=True, exist_ok=False)
    records = read_index(source / 'environment-frames.csv'); results = []
    # Every scene frame is looked at on its own, so the frames are shared out among processes; the records come out in frame order.
    look = partial(recorded_target, origin=records[0].host_batch_us)
    with (output / 'scene_targets.jsonl').open('w', encoding='utf8') as f:
        for i, result in enumerate(pipelined(frames(source / 'environment.mjpeg', records), look, workers or worker_count())):
            f.write(json.dumps(result) + '\n'); results.append(result)
            if i % 100 == 0: print(i, '/', len(records), flush=True)
    # Keep contiguous target plateaus; gaps <= 0.15s only bridge the same position.
    segments = []; current = []
    for r in results:
        if not r['target_valid']: continue
        if current:
            gap = r['host_batch_us'] - current[-1]['host_batch_us']
            dist = np.linalg.norm(np.array(r['target_norm']) - np.median([v['target_norm'] for v in current[-10:]], axis=0))
            if gap > 150000 or dist > .065:
                if len(current) >= 12: segments.append(current)
                current = []
        current.append(r)
    if len(current) >= 12: segments.append(current)
    if not segments: raise ValueError('No target segment was found on a screen in the scene frames')
    summary = []; panels = []
    with (source / 'environment.mjpeg').open('rb') as stream:
        for n, seg in enumerate(segments):
            center = np.median([v['target_norm'] for v in seg], axis=0)
            row = {'segment': n, 'start_host_us': seg[0]['host_batch_us'], 'end_host_us': seg[-1]['host_batch_us'],
                   'start_s': seg[0]['time_s'], 'end_s': seg[-1]['time_s'],
                   'duration_s': seg[-1]['time_s'] - seg[0]['time_s'], 'frames': len(seg),
                   'target_norm': center.tolist(), 'frame_ids': [v['frame'] for v in seg]}
            summary.append(row)
            mid = seg[len(seg) // 2]; rec = records[mid['frame'] - 1]
            image = cv2.imdecode(np.frombuffer(read_jpeg(stream, rec), np.uint8), 1)
            cv2.circle(image, tuple(round(v) for v in mid['target_scene']), 18, (0, 0, 255), 3)
            thumb = cv2.resize(image, (480, 270)); cv2.rectangle(thumb, (0, 0), (480, 26), (0, 0, 0), -1)
            cv2.putText(thumb, f"#{n} {row['start_s']:.2f}-{row['end_s']:.2f}s ({center[0]:.2f},{center[1]:.2f})", (4, 18), 0, .45, (0, 255, 255), 1)
            panels.append(thumb)
    while len(panels) % 4: panels.append(np.zeros_like(panels[0]))
    write_image(output / 'target_segments.jpg', np.vstack([np.hstack(panels[i:i + 4]) for i in range(0, len(panels), 4)]))
    dump_json(output / 'segments.json', summary); dump_json(output / 'scene_index_audit.json', audit_index(records, source / 'environment.mjpeg'))
    print(json.dumps(summary, indent=2)[:16000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', required=True, help='recording folder name under the project root')
    parser.add_argument('--output', required=True, help='new output folder; must not exist')
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    run(root, root / args.recording, root / args.output)


if __name__ == '__main__':
    main()
