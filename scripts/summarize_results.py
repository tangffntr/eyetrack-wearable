"""Compare accepted model estimates at identical frame IDs across focal assumptions."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
paths = {240:root/'outputs/sensitivity-f240',320:root/'outputs/eye3d-f320-final',400:root/'outputs/sensitivity-f400'}
data={}
for focal,path in paths.items():
    with (path/'samples.csv').open(newline='') as f:
        data[focal]={int(r['frame']):r for r in csv.DictReader(f) if r['status_3d']=='model_estimate'}
common=set.intersection(*(set(v) for v in data.values()))
comparisons={}
for focal in (240,400):
    angles=[]
    for frame in sorted(common):
        a=np.array([float(data[320][frame]['normal_'+k]) for k in 'xyz'])
        b=np.array([float(data[focal][frame]['normal_'+k]) for k in 'xyz'])
        angles.append(np.degrees(np.arccos(np.clip(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
    comparisons[str(focal)]={'common_accepted_frames':len(common),'direction_difference_vs_f320_deg_median':float(np.median(angles)),'direction_difference_vs_f320_deg_p95':float(np.percentile(angles,95))}
output=root/'outputs/focal_comparison.json'
output.write_text(json.dumps(comparisons,indent=2),encoding='utf8')
fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
for focal,frames in data.items():
    ordered=sorted(frames)
    t=[float(frames[i]['timestamp_s']) for i in ordered]
    axes[0].scatter(t,[float(frames[i]['model_yaw_deg']) for i in ordered],s=1,label=f'f={focal}px (assumed)')
    axes[1].scatter(t,[float(frames[i]['sphere_z']) for i in ordered],s=1,label=f'f={focal}px (assumed)')
axes[0].set_ylabel('Model yaw (deg, not calibrated gaze)')
axes[1].set_ylabel('Sphere center Z (model units)')
axes[1].set_xlabel('Host reception time (s)')
axes[0].set_title('Same 2D observations, different assumed eye-camera focal lengths')
for ax in axes:
    ax.legend(markerscale=4);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(root/'outputs/focal_sensitivity.png',dpi=150);plt.close(fig)
print(json.dumps(comparisons,indent=2))
