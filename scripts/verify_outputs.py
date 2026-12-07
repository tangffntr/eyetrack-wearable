"""Verify output coverage, finite values, preview decoding, and input hashes."""
import csv
import json
import math
from pathlib import Path

import cv2

from eyetrack.cli import digest
from eyetrack.recording import read_index

root=Path(__file__).resolve().parents[1]
run=root/'outputs/eye3d-f320-final'
metadata=json.loads((run/'metadata.json').read_text())
with (run/'samples.csv').open(newline='') as f:
    rows=list(csv.DictReader(f))
records=read_index(root/'UVC-dual-1796307558329/eye-frames.csv')
assert len(rows)==len(records)==7992
assert [int(r['frame']) for r in rows]==[r.frame for r in records]
assert not any(r['error'] for r in rows)
for row,rec in zip(rows,records):
    assert int(row['host_batch_us'])==rec.host_batch_us
    assert int(row['camera_pts_ticks'])==rec.camera_pts_ticks
    for key in ('pupil_x_px','sphere_x','sphere_y','sphere_z','normal_x','normal_y','normal_z','model_input_timestamp_s'):
        assert not row[key] or math.isfinite(float(row[key]))
assert digest(Path(metadata['video']))==metadata['video_sha256']
assert digest(root/'UVC-dual-1796307558329/eye-frames.csv')==metadata['index_sha256']
video_info={}
for name,expected in [('pupil_overlay.mp4',(320,240)),('model_preview.mp4',(960,540))]:
    cap=cv2.VideoCapture(str(run/'preview'/name))
    assert cap.isOpened()
    count=0
    while True:
        ok,image=cap.read()
        if not ok:break
        assert (image.shape[1],image.shape[0])==expected
        count+=1
    fps=cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert count>1900
    video_info[name]={'decoded_frames':count,'fps':fps,'resolution':expected,'duration_seconds':count/fps}
result={'all_input_rows_accounted_for':True,'input_frames':len(rows),'processing_errors':0,
        'original_video_hash_matches':True,'original_index_hash_matches':True,'videos':video_info}
(run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
