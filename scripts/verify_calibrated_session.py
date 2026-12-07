"""Verify session outputs and summarize retained and unscreened validation errors."""
from pathlib import Path
from collections import Counter
import csv
import json

import cv2
import numpy as np

from eyetrack.cli import digest,dump_json
from eyetrack.mapping import predict
from eyetrack.scene_demo import nearest_index

root=Path(__file__).resolve().parents[1]
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--run',default='outputs/session-1796441282847-mapped-stable')
args=parser.parse_args()
out=root/args.run
model=json.loads((out/'mapping.json').read_text())
correspondences=json.loads((out/'correspondences.json').read_text())
with (root/'outputs/session-1796441282847-eye2d/samples.csv').open() as f:eye=list(csv.DictReader(f))
targets=[json.loads(line) for line in (root/'outputs/session-1796441282847-calibration/scene_targets.jsonl').open()]
times=[r['host_batch_us'] for r in targets]
metrics=[]
for c in correspondences:
 rows=[r for r in eye if c['window_start_us']<=int(r['host_batch_us'])<=c['window_end_us']]
 errs=[];frame_ids=[]
 for row in rows:
  if row['status_2d']!='valid':continue
  target=targets[nearest_index(times,int(row['host_batch_us']))]
  if not target['target_valid'] or abs(target['host_batch_us']-int(row['host_batch_us']))>20000:continue
  pred=predict(model,[[float(row['pupil_x_px']),float(row['pupil_y_px'])]])[0]*model['output_scale']
  errs.append(float(np.linalg.norm(pred-target['target_scene'])));frame_ids.append(int(row['frame']))
 valid_points=np.array([[float(r['pupil_x_px']),float(r['pupil_y_px'])] for r in rows if r['status_2d']=='valid'])
 p05=np.percentile(valid_points,5,axis=0);p95=np.percentile(valid_points,95,axis=0);spread=float(np.linalg.norm(p95-p05))
 metrics.append({'target_id':c['target_id'],'role':c['role'],'window_frames':len(rows),'detector_valid_frames':len(valid_points),'paired_frames':len(errs),'pairing_dropped_frames':len(valid_points)-len(errs),'posthoc_eye_outlier_filter_applied':False,
                 'median_px':float(np.median(errs)),'p95_px':float(np.percentile(errs,95)),
                 'rms_px':float(np.sqrt(np.mean(np.square(errs)))),
                 'eye_p05_p95_diagonal_px':spread,'stability_warning':spread>5,
                 'frame_ids':frame_ids})
dump_json(out/'unfiltered_window_evaluation.json',metrics)
cap=cv2.VideoCapture(str(out/'calibrated_scene_overlay.mp4'));count=0
while True:
 ok,frame=cap.read()
 if not ok:break
 assert frame.shape==(720,1280,3);count+=1
cap.release()
with (out/'scene_associations.csv').open() as f:assoc=list(csv.DictReader(f))
assert count==len(assoc)
assert len(eye)==11681 and len(targets)==2843
assert not any(row['error'] for row in eye)
original=json.loads((out/'report.json').read_text())['sources']
assert all(digest(root/path)==hash_ for path,hash_ in original.items())
verification={'input_eye_frames':len(eye),'input_scene_frames':len(targets),'all_eye_processing_errors':0,
              'decoded_output_frames':count,'association_rows':len(assoc),'status_counts':dict(Counter(r['status'] for r in assoc)),
              'source_hashes_unchanged':True,'repeated_scene_frames':sum(r['repeated_scene_frame']=='True' for r in assoc)}
dump_json(out/'verification.json',verification)
print(json.dumps(verification,indent=2))
print('UNFILTERED VALIDATION:', [{k:v for k,v in r.items() if k!='frame_ids'} for r in metrics if r['role'] in ('validation_unseen','validation_repeated_center','postcheck_repeated_center')])
