"""Read installed API details and try one genuine eye frame without saving results."""
import csv
import importlib.metadata
import inspect
from pathlib import Path

import cv2
import numpy as np
from pupil_detectors import Detector2D
from pye3d.camera import CameraModel
from pye3d.detector_3d import Detector3D, DetectorMode

root = Path(__file__).resolve().parents[1]
for name in ("numpy", "pupil-detectors", "pye3d", "opencv-python", "opencv-python-headless"):
    try:
        print(name, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        pass
print("CameraModel", inspect.signature(CameraModel))
print("Detector3D", inspect.signature(Detector3D))
print("Mode", list(DetectorMode))
print("update", inspect.signature(Detector3D.update_and_detect))
print("Detector3D docs", inspect.getdoc(Detector3D))
source_dir = root / "UVC-dual-1796307558329"
with (source_dir / "eye-frames.csv").open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))[:80]
d2 = Detector2D()
camera = CameraModel(focal_length=320.0, resolution=(320, 240))
d3 = Detector3D(camera=camera, long_term_mode=DetectorMode.blocking)
print("default properties", d3.get_properties() if hasattr(d3, "get_properties") else "not exposed")
with (source_dir / "eye.mjpeg").open("rb") as f:
    for i, row in enumerate(rows):
        f.seek(int(row["offset_bytes"]))
        gray = cv2.imdecode(np.frombuffer(f.read(int(row["size_bytes"])), np.uint8), cv2.IMREAD_GRAYSCALE)
        result = d2.detect(gray)
        result["timestamp"] = (int(row["host_batch_us"]) - int(rows[0]["host_batch_us"])) / 1e6
        if i == 0:
            print("2D", result)
        out = d3.update_and_detect(result, gray)
        if i in (0, 1, 79):
            print("3D", i, out)
if hasattr(d3, "cleanup"):
    d3.cleanup()
