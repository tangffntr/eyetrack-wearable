"""Verify transferred overlay and visualize calibration support versus new eye samples."""
from pathlib import Path
import csv
import json
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eyetrack.cli import digest,dump_json

root=Path(__file__).resolve().parents[1]
out=root/'outputs/session-1796457594699-mapped'
settings=json.loads((out/'settings.json').read_text())
with (root/'outputs/session-1796457594699-eye2d/samples.csv').open() as f:eye=list(csv.DictReader(f))
with (out/'gaze_samples.csv').open() as f:gaze=list(csv.DictReader(f))
with (out/'scene_associations.csv').open() as f:assoc=list(csv.DictReader(f))
assert len(eye)==len(gaze)==1661
assert [r['frame'] for r in eye]==[r['eye_frame'] for r in gaze]
assert not any(r['error'] for r in eye)
assert all(digest(Path(path))==value for path,value in settings['source_hashes'].items())
cap=cv2.VideoCapture(str(out/'transferred_calibration_overlay.mp4'));count=0
while True:
    ok,image=cap.read()
    if not ok:break
    assert image.shape==(720,1280,3);count+=1
cap.release()
assert count==len(assoc)==403
for row in assoc:
    if row['status'] in ('mapped_in_support','extrapolated'):
        assert abs(int(row['host_delta_us']))<=20000
        assert 0<=float(row['x_scene_px'])<1920 and 0<=float(row['y_scene_px'])<1080
fig,ax=plt.subplots(figsize=(8,6))
hull=np.array(settings['support_hull_eye_pixels']);closed=np.vstack([hull,hull[0]])
ax.fill(closed[:,0],closed[:,1],alpha=.15,color='tab:green',label='Previous 8-point calibration support')
for status,color in [('mapped_in_support','tab:green'),('extrapolated','tab:orange'),('out_of_scene','tab:red')]:
    points=np.array([[float(r['pupil_x_px']),float(r['pupil_y_px'])] for r,g in zip(eye,gaze) if g['mapping_status']==status])
    if len(points):ax.scatter(points[:,0],points[:,1],s=5,alpha=.5,color=color,label=f'{status} ({len(points)})')
ax.set_xlim(140,310);ax.set_ylim(190,40);ax.set_xlabel('Pupil x (eye pixels)');ax.set_ylabel('Pupil y (eye pixels)')
ax.set_title('New pupil samples versus previous calibration support')
ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'calibration_support_comparison.png',dpi=150);plt.close(fig)
report={'eye_rows':len(eye),'gaze_rows':len(gaze),'scene_input_decoded':403,'video_frames_decoded':count,
        'association_rows':len(assoc),'source_hashes_unchanged':True,'eye_processing_errors':0,
        'max_host_pair_difference_ms':max(abs(int(r['host_delta_us'])) for r in assoc)/1000,
        'repeated_scene_frames':sum(r['repeated_scene_frame']=='True' for r in assoc),
        'status_counts':dict(Counter(r['status'] for r in assoc))}
dump_json(out/'verification.json',report)
print(json.dumps(report,indent=2))
