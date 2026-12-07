"""Replay identical accepted 2D observations with different assumed focal lengths."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from eyetrack.cli import FIELDS, clean, dump_json, summarize
from eyetrack.diagnostics import write_plots
from eyetrack.model3d import EyeModel, model_columns
from eyetrack.recording import read_index, read_jpeg

root = Path(__file__).resolve().parents[1]
source = root / "outputs/eye3d-f320-final"
config = json.loads((source / "config.json").read_text())
with (source / "samples.csv").open(newline="") as f:
    baseline = list(csv.DictReader(f))
with (source / "raw_detections.jsonl").open() as f:
    raw = [json.loads(line) for line in f]
records = read_index(root / config["recording_dir"] / config["eye_index"])
assert len(records) == len(baseline) == len(raw)
results = {}
for focal in config["camera"]["sensitivity_focal_lengths_px"]:
    output = root / f"outputs/sensitivity-f{focal:g}"
    output.mkdir(exist_ok=False)
    model = EyeModel(tuple(config["expected_resolution"]), focal, config["model_3d"])
    rows = []
    started = time.perf_counter()
    model_keys = set(FIELDS[FIELDS.index("confidence_3d"):])
    with (root / config["recording_dir"] / config["eye_video"]).open("rb") as video:
        for rec, base, detection in zip(records, baseline, raw):
            row = {key: value for key, value in base.items() if key not in model_keys}
            for key in ("timestamp_s", "pupil_x_px", "pupil_y_px", "ellipse_axis0_px", "ellipse_axis1_px", "ellipse_angle_deg", "confidence_2d"):
                row[key] = float(row[key]) if row[key] else None
            row["frame"] = rec.frame
            row["status_3d"] = "invalid_2d"
            if row["status_2d"] == "valid":
                gray = cv2.imdecode(np.frombuffer(read_jpeg(video, rec), np.uint8), 0)
                t0 = time.perf_counter()
                result, row["status_3d"] = model.update(detection["2d"], gray)
                row.update(model_columns(result))
                row["model_ms"] = (time.perf_counter()-t0)*1000
            rows.append(clean(row))
    model.close()
    with (output / "samples.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    summary=summarize(rows)
    summary["input_focal_length_px"] = focal
    summary["replay_seconds"] = time.perf_counter()-started
    summary["source_2d_run"] = str(source)
    dump_json(output / "summary.json",summary)
    cfg=json.loads(json.dumps(config));cfg["camera"]["focal_length_px"]=focal
    dump_json(output / "config.json",cfg)
    write_plots(rows,output)
    results[str(focal)] = summary
    print(f"Focal {focal}: {summary['status_3d']}",flush=True)
dump_json(root/'outputs/focal_sensitivity_summary.json',results)
