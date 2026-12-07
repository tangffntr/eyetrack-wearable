"""Command-line processing of indexed eye recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detection import PupilDetector, detection_columns
from .model3d import EyeModel, model_columns
from .recording import audit_index, read_index, read_jpeg

FIELDS = [
    "frame", "offset_bytes", "size_bytes", "host_batch_us", "camera_pts_ticks", "timestamp_s",
    "status_2d", "status_3d", "error", "confidence_2d", "pupil_x_px", "pupil_y_px",
    "ellipse_axis0_px", "ellipse_axis1_px", "ellipse_angle_deg", "confidence_3d", "model_confidence", "model_input_timestamp_s",
    "sphere_x", "sphere_y", "sphere_z", "sphere_radius", "normal_x", "normal_y", "normal_z",
    "circle_center_x", "circle_center_y", "circle_center_z", "pupil_radius_model",
    "model_yaw_deg", "model_pitch_deg", "detect_ms", "model_ms", "decode_ms",
]


def clean(value):
    """JSON/CSV must not silently contain NaN or infinity."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def dump_json(path: Path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def distribution(rows: list[dict], key: str) -> dict:
    values = np.asarray([r[key] for r in rows if r.get(key) is not None], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return {"count": len(values), "median": np.median(values), "p05": np.percentile(values, 5),
            "p95": np.percentile(values, 95), "min": values.min(), "max": values.max()}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    valid = [r for r in rows if r["status_2d"] == "valid"]
    model = [r for r in rows if r["status_3d"] == "model_estimate"]
    summary = {
        "frames": n,
        "status_2d": dict(Counter(r["status_2d"] for r in rows)),
        "status_3d": dict(Counter(r["status_3d"] for r in rows)),
        "accepted_2d_fraction_all_input_frames": len(valid) / n if n else 0,
        "post_warmup_model_fraction_all_input_frames": len(model) / n if n else 0,
        "quality_warning": "These are heuristic acceptance rates, not measured detection accuracy or gaze accuracy.",
        "distributions": {k: distribution(rows, k) for k in ["confidence_2d", "confidence_3d", "detect_ms", "model_ms", "decode_ms"]},
        "accepted_2d_distributions": {k: distribution(valid, k) for k in ["pupil_x_px", "pupil_y_px", "ellipse_axis0_px", "ellipse_axis1_px"]},
        "post_warmup_model_distributions": {k: distribution(model, k) for k in ["sphere_x", "sphere_y", "sphere_z", "model_yaw_deg", "model_pitch_deg"]},
    }
    jumps = []
    center_jumps = []
    previous = None
    for row in model:
        if previous is not None and row["timestamp_s"] - previous["timestamp_s"] <= 0.03:
            a = np.array([previous.get("normal_" + k, np.nan) for k in "xyz"], dtype=float)
            b = np.array([row.get("normal_" + k, np.nan) for k in "xyz"], dtype=float)
            if np.isfinite(a).all() and np.isfinite(b).all():
                jumps.append(math.degrees(math.acos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
            a = np.array([previous.get("sphere_" + k, np.nan) for k in "xyz"], dtype=float)
            b = np.array([row.get("sphere_" + k, np.nan) for k in "xyz"], dtype=float)
            if np.isfinite(a).all() and np.isfinite(b).all():
                center_jumps.append(np.linalg.norm(a - b))
        previous = row
    summary["adjacent_direction_change_deg"] = distribution([{"v":v} for v in jumps], "v")
    summary["adjacent_center_change_model_units"] = distribution([{"v":v} for v in center_jumps], "v")
    return clean(summary)


def run(args):
    root = Path(args.root).resolve() if getattr(args, "root", None) else Path(args.config).resolve().parent.parent
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    recording = root / config["recording_dir"]
    video = recording / config["eye_video"]
    index = recording / config["eye_index"]
    records = read_index(index)
    audit = audit_index(records, video)
    if args.max_frames:
        records = records[:args.max_frames]
    if not records:
        raise ValueError("No input frames")
    focal = args.focal if args.focal is not None else config["camera"]["focal_length_px"]
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("Focal length must be positive and finite")
    config["camera"]["focal_length_px"] = focal
    base = root / config["output_dir"]
    output = base / (args.run_name or f"{datetime.now():%Y%m%d-%H%M%S}-f{focal:g}")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "video": str(video), "video_sha256": digest(video), "index_sha256": digest(index),
        "python": platform.python_version(), "platform": platform.platform(),
        "cli_arguments": vars(args),
        "processed_frame_range": [records[0].frame, records[-1].frame],
        "source_sha256": {str(p.relative_to(root)): digest(p) for p in sorted((root / "src").rglob("*.py"))},
        "lockfile_sha256": digest(root / "uv.lock") if (root / "uv.lock").exists() else None,
        "packages": {n: importlib.metadata.version(n) for n in ["numpy", "pupil-detectors", "pye3d", "opencv-python", "matplotlib"]},
        "timing": "timestamp_s=(host_batch_us-first_host_batch_us)/1e6; host reception time, NOT exposure time",
        "geometry": "Assumed intrinsics. Pye3d eye-camera model only; no visual-axis calibration, no scene mapping, no validated physical scale.",
        "axis_angles": "Diagnostic yaw=atan2(normal_x,-normal_z); pitch=atan2(normal_y,hypot(normal_x,normal_z)); not calibrated gaze angles.",
        "preview": "CFR downsampled preview; scientific samples retain original timestamps.",
    }
    dump_json(output / "config.json", config)
    dump_json(output / "metadata.json", metadata)
    dump_json(output / "index_audit.json", audit)
    detector = PupilDetector(config["detector_2d"])
    model = EyeModel(tuple(config["expected_resolution"]), focal, config["model_3d"]) if not args.only_2d else None
    preview = None
    if not args.no_preview and config.get("render_previews", True):
        from .diagnostics import PreviewWriter
        preview = PreviewWriter(output, tuple(config["expected_resolution"]), config["preview_fps"])
    rows = []
    started = time.perf_counter()
    first_time = records[0].host_batch_us
    try:
        with video.open("rb") as source, (output / "samples.csv").open("w", newline="", encoding="utf-8") as dest, (output / "raw_detections.jsonl").open("w", encoding="utf-8") as raw:
            writer = csv.DictWriter(dest, fieldnames=FIELDS)
            writer.writeheader()
            for rec in records:
                row = {"frame":rec.frame, "offset_bytes":rec.offset_bytes, "size_bytes":rec.size_bytes,
                       "host_batch_us":rec.host_batch_us, "camera_pts_ticks":rec.camera_pts_ticks,
                       "timestamp_s":(rec.host_batch_us-first_time)/1e6,
                       "status_2d":"not_processed", "status_3d":"not_processed", "error":""}
                gray = None
                result2d = result3d = None
                try:
                    t0 = time.perf_counter()
                    jpeg = read_jpeg(source, rec)
                    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
                    row["decode_ms"] = (time.perf_counter()-t0)*1000
                    if gray is None:
                        raise ValueError("JPEG decoder returned no image")
                    if (gray.shape[1], gray.shape[0]) != tuple(config["expected_resolution"]):
                        wrong_shape = gray.shape
                        gray = None
                        raise ValueError(f"Unexpected resolution {wrong_shape}")
                    t0 = time.perf_counter()
                    result2d, row["status_2d"] = detector.detect(gray, row["timestamp_s"])
                    row["detect_ms"] = (time.perf_counter()-t0)*1000
                    row.update(detection_columns(result2d))
                    if row["status_2d"] == "valid" and model:
                        t0 = time.perf_counter()
                        result3d, row["status_3d"] = model.update(result2d, gray)
                        row["model_ms"] = (time.perf_counter()-t0)*1000
                        row.update(model_columns(result3d))
                    else:
                        row["status_3d"] = "not_requested" if model is None else "invalid_2d"
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"
                    if row["status_2d"] == "not_processed":
                        row["status_2d"] = "processing_error"
                    row["status_3d"] = "processing_error"
                row = clean(row)
                writer.writerow(row)
                raw.write(json.dumps(clean({"frame": rec.frame, "2d": result2d, "3d": result3d}), allow_nan=False)+"\n")
                rows.append(row)
                if preview:
                    preview.write(gray, row)
                if len(rows) % 500 == 0:
                    dest.flush()
                    raw.flush()
                    print(f"Processed {len(rows)}/{len(records)} frames in {time.perf_counter()-started:.1f}s", flush=True)
    finally:
        if preview:
            preview.close()
        if model:
            model.close()
    summary = summarize(rows)
    summary["elapsed_seconds_with_preview"] = time.perf_counter()-started
    summary["input_focal_length_px"] = focal
    dump_json(output / "summary.json", summary)
    with (output / "failures.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(r for r in rows if r["status_2d"] != "valid" or r["status_3d"] not in ("model_estimate", "not_requested"))
    from .diagnostics import write_plots
    write_plots(rows, output)
    print(json.dumps({"output": str(output), "summary": summary}, ensure_ascii=False, indent=2))
    if all(r["status_2d"] == "processing_error" for r in rows):
        raise RuntimeError("All frames failed; inspect failures.csv")
    if model and not any(r.get("confidence_3d") is not None for r in rows):
        raise RuntimeError("No 3D model results returned; inspect failures.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eye_experiment.json")
    parser.add_argument("--root", help="project root directory; default: two folders above the config file")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--focal", type=float)
    parser.add_argument("--run-name")
    parser.add_argument("--only-2d", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("--run-name must be a single directory name")
    run(args)


if __name__ == "__main__":
    main()
