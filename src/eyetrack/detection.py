"""Validate and adapt the native Pupil Labs 2D detector output."""

from __future__ import annotations

from typing import Any

import numpy as np


def assess_detection(result: dict[str, Any], resolution: tuple[int, int], settings: dict) -> str:
    """Classify geometry without claiming that detector confidence is accuracy."""
    ellipse = result.get("ellipse") or {}
    try:
        center = np.asarray(ellipse["center"], dtype=float)
        axes = np.asarray(ellipse["axes"], dtype=float)
        angle = float(ellipse["angle"])
        confidence = float(result["confidence"])
    except (KeyError, TypeError, ValueError):
        return "invalid_ellipse"
    if center.shape != (2,) or axes.shape != (2,):
        return "invalid_ellipse"
    if not np.isfinite(np.r_[center, axes, angle, confidence]).all():
        return "nonfinite_detection"
    width, height = resolution
    if not (0 <= center[0] < width and 0 <= center[1] < height):
        return "center_out_of_frame"
    if np.min(axes) < settings["min_axis_px"] or np.max(axes) > settings["max_axis_px"]:
        return "implausible_axes"
    if confidence < settings["min_confidence"]:
        return "low_confidence"
    return "valid"


class PupilDetector:
    def __init__(self, settings: dict):
        from pupil_detectors import Detector2D

        self.detector = Detector2D(settings.get("native_properties", {}))
        self.settings = settings

    def detect(self, gray: np.ndarray, timestamp: float) -> tuple[dict, str]:
        import cv2

        image = np.ascontiguousarray(gray, dtype=np.uint8)
        kernel = int(self.settings.get("median_blur_size", 0))
        if kernel:
            if kernel < 3 or kernel % 2 != 1:
                raise ValueError("median_blur_size must be zero or an odd number >= 3")
            image = cv2.medianBlur(image, kernel)
        result = self.detector.detect(image)
        result["timestamp"] = float(timestamp)
        status = assess_detection(result, (gray.shape[1], gray.shape[0]), self.settings)
        return result, status


def detection_columns(result: dict | None) -> dict:
    if not result:
        return {}
    ellipse = result.get("ellipse") or {}
    center = ellipse.get("center", (None, None))
    axes = ellipse.get("axes", (None, None))
    return {
        "confidence_2d": result.get("confidence"),
        "pupil_x_px": center[0],
        "pupil_y_px": center[1],
        "ellipse_axis0_px": axes[0],
        "ellipse_axis1_px": axes[1],
        "ellipse_angle_deg": ellipse.get("angle"),
    }
