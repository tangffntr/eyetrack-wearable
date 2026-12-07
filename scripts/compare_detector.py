"""Compare native detector settings on a fixed sample, not an accuracy benchmark."""
from pathlib import Path
import csv
import json
import time

import cv2
import numpy as np
from pupil_detectors import Detector2D

from eyetrack.recording import write_image

root = Path(__file__).resolve().parents[1]
folder = root / "outputs" / "detector-comparison"
folder.mkdir(exist_ok=False, parents=True)
with (root / "UVC-dual-1796307558329/eye-frames.csv").open() as f:
    rows = list(csv.DictReader(f))[::80]
variants = {
    "default": ({}, 0),
    "median3": ({}, 3),
    "median5": ({}, 5),
    "median7": ({}, 7),
    "canny80": ({"canny_treshold": 80}, 0),
    "canny40": ({"canny_treshold": 40}, 0),
    "median3_canny80": ({"canny_treshold": 80}, 3),
    "median5_canny80": ({"canny_treshold": 80}, 5),
    "median5_canny40": ({"canny_treshold": 40}, 5),
    "median5_support": ({"canny_treshold": 80, "strong_perimeter_ratio_range_min": 0.6}, 5),
}
all_results = {}
with (root / "UVC-dual-1796307558329/eye.mjpeg").open("rb") as source:
    frames = []
    for row in rows:
        source.seek(int(row["offset_bytes"]))
        gray = cv2.imdecode(np.frombuffer(source.read(int(row["size_bytes"])), np.uint8), 0)
        frames.append(gray)
for name, (properties, median) in variants.items():
    detector = Detector2D(properties)
    result_rows = []
    t0 = time.perf_counter()
    for row, gray in zip(rows, frames):
        inp = cv2.medianBlur(gray, median) if median else gray
        result = detector.detect(inp)
        result_rows.append({"frame": int(row["frame"]), **result})
    good = [r for r in result_rows if r["confidence"] >= .6 and min(r["ellipse"]["axes"]) >= 20]
    all_results[name] = {"accepted":len(good),"total":len(rows), "seconds":time.perf_counter()-t0,
                         "native_properties": detector.get_properties(), "results":result_rows}
    panels = []
    for gray, row in zip(frames[::4], result_rows[::4]):
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        ellipse = row["ellipse"]
        if row["confidence"] >= .6:
            cv2.ellipse(image, tuple(round(v) for v in ellipse["center"]), tuple(round(v/2) for v in ellipse["axes"]), ellipse["angle"], 0,360,(0,255,0),1)
        cv2.putText(image, f"{row['frame']} c={row['confidence']:.2f}", (5,230),0,.45,(0,200,255),1)
        panels.append(image)
    while len(panels)%5: panels.append(np.zeros_like(panels[0]))
    grid=np.vstack([np.hstack(panels[i:i+5]) for i in range(0,len(panels),5)])
    write_image(folder/(name+'.jpg'),grid)
    print(name, len(good), '/', len(rows),flush=True)
(folder/'comparison.json').write_text(json.dumps(all_results,indent=2),encoding='utf8')
