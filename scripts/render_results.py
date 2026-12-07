"""Re-render diagnostics from saved measurements without repeating eye-model fitting."""
import csv
import json
from pathlib import Path
import argparse

import cv2
import numpy as np

from eyetrack.diagnostics import PreviewWriter, write_plots
from eyetrack.recording import read_index, read_jpeg

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
source = args.run.resolve()
config = json.loads((source / "config.json").read_text())
with (source / "samples.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    for key, value in list(row.items()):
        if key in ("status_2d", "status_3d", "error"):
            continue
        row[key] = float(value) if value else None
    row["frame"] = int(row["frame"])
records = read_index(root / config["recording_dir"] / config["eye_index"])
args.output.mkdir(parents=True, exist_ok=False)
lookup = {r.frame:r for r in records}
writer = PreviewWriter(args.output, tuple(config["expected_resolution"]), config["preview_fps"])
try:
    with (root / config["recording_dir"] / config["eye_video"]).open("rb") as stream:
        for row in rows:
            gray = cv2.imdecode(np.frombuffer(read_jpeg(stream, lookup[row["frame"]]), np.uint8), 0)
            writer.write(gray, row)
finally:
    writer.close()
write_plots(rows, args.output)
print(args.output)
