"""Export every original eye sample through the session mapping, without interpolation."""
from pathlib import Path
import csv
import json
import numpy as np
from eyetrack.mapping import predict

root=Path(__file__).resolve().parents[1]
out=root/'outputs/session-1796441282847-mapped-stable'
model=json.loads((out/'mapping.json').read_text())
with (root/'outputs/session-1796441282847-eye2d/samples.csv').open(newline='') as f:
    rows=list(csv.DictReader(f))
fields=['eye_frame','host_batch_us','timestamp_s','status_2d','mapping_status','x_scene_px','y_scene_px']
with (out/'gaze_samples.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for r in rows:
        point=None;status=r['status_2d']
        if status=='valid':
            point=predict(model,[[float(r['pupil_x_px']),float(r['pupil_y_px'])]])[0]*model['output_scale']
            status='mapped' if 0<=point[0]<1920 and 0<=point[1]<1080 else 'out_of_scene'
        writer.writerow(dict(zip(fields,[r['frame'],r['host_batch_us'],r['timestamp_s'],r['status_2d'],status,point[0] if point is not None else '',point[1] if point is not None else ''])))
print(out/'gaze_samples.csv',len(rows))
