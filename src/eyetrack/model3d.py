"""Sequential pye3d adapter; all geometry is explicitly experimental."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def model_columns(result: dict | None) -> dict[str, Any]:
    if not result:
        return {}
    sphere = result.get("sphere") or {}
    circle = result.get("circle_3d") or {}
    columns = {"confidence_3d": result.get("confidence"), "model_confidence": result.get("model_confidence"), "model_input_timestamp_s": result.get("model_input_timestamp_s"), "sphere_radius": sphere.get("radius")}
    for prefix, values in (
        ("sphere", sphere.get("center")),
        ("normal", circle.get("normal")),
        ("circle_center", circle.get("center")),
    ):
        if values is not None and len(values) == 3:
            for name, value in zip("xyz", values):
                columns[f"{prefix}_{name}"] = value
    columns["pupil_radius_model"] = circle.get("radius")
    normal = circle.get("normal")
    if normal is not None:
        x, y, z = map(float, normal)
        if np.isfinite([x, y, z]).all() and np.linalg.norm([x, y, z]) > 0:
            # A forward-looking eye faces the eye camera: reference direction -Z.
            columns["model_yaw_deg"] = math.degrees(math.atan2(x, -z))
            columns["model_pitch_deg"] = math.degrees(math.atan2(y, math.hypot(x, z)))
    return columns


def assess_model(result: dict, min_confidence: float, min_model_confidence: float = 0.5) -> str:
    try:
        circle = result["circle_3d"]
        sphere = result["sphere"]
        normal = np.asarray(circle["normal"], dtype=float)
        center = np.asarray(sphere["center"], dtype=float)
        pupil_center = np.asarray(circle["center"], dtype=float)
        model_confidence = float(result.get("model_confidence", 0.0))
        radius = float(sphere["radius"])
        confidence = float(result["confidence"])
        pupil_radius = float(circle["radius"])
    except (KeyError, TypeError, ValueError):
        return "invalid_model_geometry"
    if normal.shape != (3,) or center.shape != (3,) or pupil_center.shape != (3,):
        return "invalid_model_geometry"
    if not np.isfinite(np.r_[normal, center, pupil_center, radius, confidence, model_confidence, pupil_radius]).all():
        return "nonfinite_model"
    if np.linalg.norm(normal) < 1e-6 or radius <= 0 or pupil_radius <= 0:
        return "invalid_model_geometry"
    if float(result.get("model_confidence", 0.0)) < min_model_confidence:
        return "model_out_of_range"
    if confidence < min_confidence:
        return "low_3d_detection_confidence"
    return "model_estimate"


class EyeModel:
    def __init__(self, resolution: tuple[int, int], focal_length_px: float, settings: dict):
        from pye3d.camera import CameraModel
        from pye3d.detector_3d import Detector3D, DetectorMode

        self.detector = Detector3D(
            camera=CameraModel(focal_length=focal_length_px, resolution=resolution),
            long_term_mode=DetectorMode.blocking,
        )
        self.settings = settings
        self.first_valid_time: float | None = None
        self.last_valid_time: float | None = None
        self.segment = 0

    def update(self, detection: dict, gray: np.ndarray) -> tuple[dict, str]:
        timestamp = float(detection["timestamp"])
        if self.last_valid_time is not None and timestamp <= self.last_valid_time:
            timestamp = self.last_valid_time + 0.000001
            detection = dict(detection, timestamp=timestamp)
        gap = self.last_valid_time is not None and timestamp - self.last_valid_time > self.settings["max_input_gap_seconds"]
        if self.first_valid_time is None:
            self.first_valid_time = timestamp
        result = self.detector.update_and_detect(detection, gray)
        self.last_valid_time = timestamp
        result["model_input_timestamp_s"] = timestamp
        status = assess_model(result, self.settings["min_confidence"], self.settings.get("min_model_confidence", 0.5))
        if status == "model_estimate" and timestamp - self.first_valid_time < self.settings["warmup_seconds"]:
            status = "warmup_estimate"
        elif status == "model_estimate" and gap:
            status = "post_gap_estimate"
        return result, status

    def close(self):
        if hasattr(self.detector, "cleanup"):
            self.detector.cleanup()
