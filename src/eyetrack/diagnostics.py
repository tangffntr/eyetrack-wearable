"""Offline video previews and plots for eye-tracking diagnostics.

The videos are constant-frame-rate previews sampled from ``timestamp_s``; they
are not real-time playback of every source frame. Timestamps are host reception
(or pipeline) times, not camera exposure times. The model view uses assumed
intrinsics and the generic projection ``(x/z, y/z)`` in model units. It is a
schematic, not an anatomical reconstruction, and no scene gaze is estimated.
Detector/model confidence is descriptive and must not be interpreted as
accuracy. No blink labels are inferred here.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .recording import write_image


_ROW_FIELDS = (
    "frame", "timestamp_s", "status_2d", "status_3d", "pupil_x_px",
    "pupil_y_px", "ellipse_axis0_px", "ellipse_axis1_px",
    "ellipse_angle_deg", "confidence_2d", "confidence_3d", "sphere_x",
    "sphere_y", "sphere_z", "sphere_radius", "normal_x", "normal_y",
    "normal_z", "model_yaw_deg", "model_pitch_deg",
)


def _number(value: Any) -> float | None:
    """Return a finite float, tolerating missing values and pandas-style NaNs."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _status(row: dict, field: str) -> str:
    value = row.get(field)
    return str(value).strip() if value is not None and str(value).strip() else "unknown"


def _clean_json(value: Any) -> Any:
    """Convert common NumPy values and non-finite numbers to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class PreviewWriter:
    """Write timestamp-sampled eye video previews and a small PNG sample set.

    Args:
        output_dir: Directory for ``pupil_overlay.mp4``, ``model_preview.mp4``
            and ``samples/``. The source frame is a grayscale eye crop; it is
            converted to BGR for annotations.
        resolution: Source frame size as ``(width, height)``; the project eye
            camera commonly uses ``(320, 240)``.
        preview_fps: Constant frame rate of the output files. At 30 fps, at
            most one source frame is emitted for each 1/30-second timestamp
            interval. Frames are never duplicated to stretch playback.

    Rows with missing geometry are accepted. Statuses other than an explicit
    case-insensitive ``"valid"`` never produce a bright, reliable-looking
    eye-direction marker. Unknown statuses are rendered in faint gray.
    """

    def __init__(self, output_dir: Path, resolution: tuple[int, int], preview_fps: float = 30):
        self.output_dir = Path(output_dir)
        if len(resolution) != 2 or int(resolution[0]) <= 0 or int(resolution[1]) <= 0:
            raise ValueError("resolution must be positive (width, height)")
        self.width, self.height = int(resolution[0]), int(resolution[1])
        self.preview_fps = float(preview_fps)
        if not math.isfinite(self.preview_fps) or self.preview_fps <= 0:
            raise ValueError("preview_fps must be a finite positive number")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._writers: list[cv2.VideoWriter] = []
        self._closed = False
        self._first_timestamp: float | None = None
        self._next_sample_elapsed = 0.0
        self._last_timestamp: float | None = None
        self._sampled_frames = 0
        self._time_sample_slots: set[int] = set()
        self._low_quality_samples = 0
        self._sample_dir = self.output_dir / "samples"
        self._sample_dir.mkdir(exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        try:
            for name, size in (("pupil_overlay.mp4", (self.width, self.height)),
                               ("model_preview.mp4", (960, 540))):
                writer = cv2.VideoWriter(str(self.output_dir / name), fourcc,
                                         self.preview_fps, size, True)
                if not writer.isOpened():
                    writer.release()
                    raise RuntimeError(
                        f"Could not open video writer for {self.output_dir / name}; "
                        "this OpenCV build may not support the mp4v codec"
                    )
                self._writers.append(writer)
        except Exception:
            self.close()
            raise

    def write(self, gray: np.ndarray | None, row: dict) -> None:
        """Optionally append a sampled grayscale eye frame with diagnostic overlays.

        Timestamps that are missing, non-finite, or earlier than the preceding
        timestamp are ignored. The first frame is emitted immediately; later
        frames are emitted only when they reach the next timestamp-based CFR
        sample time. This intentionally does not duplicate frames across gaps.
        """
        if self._closed:
            raise RuntimeError("PreviewWriter is closed")
        if gray is None:
            return
        image = np.asarray(gray)
        if image.ndim != 2 or image.shape != (self.height, self.width):
            raise ValueError(f"gray must have shape {(self.height, self.width)}")
        timestamp = _number(row.get("timestamp_s"))
        if timestamp is None:
            return
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            return
        self._last_timestamp = timestamp
        if self._first_timestamp is None:
            self._first_timestamp = timestamp
        elapsed = max(0.0, timestamp - self._first_timestamp)
        if elapsed + 1e-9 < self._next_sample_elapsed:
            return

        base = cv2.cvtColor(np.ascontiguousarray(image, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
        pupil = base.copy()
        model = np.zeros((540, 960, 3), dtype=np.uint8)
        self._draw_status(pupil, row, "2D")
        self._draw_ellipse(pupil, row)
        self._draw_model(model, base, row)
        self._writers[0].write(pupil)
        self._writers[1].write(model)
        self._sampled_frames += 1
        slot = int(math.floor(elapsed / 5.0 + 1e-9))
        if slot not in self._time_sample_slots and len(self._time_sample_slots) < 14:
            self._time_sample_slots.add(slot)
            self._save_sample(base, row, f"time_{slot * 5:04d}s")
        elif self._is_low_quality(row) and self._low_quality_samples < 3:
            self._low_quality_samples += 1
            self._save_sample(base, row, f"low_quality_{self._low_quality_samples:02d}")
        self._next_sample_elapsed = (math.floor(elapsed * self.preview_fps + 1e-9) + 1) / self.preview_fps

    def close(self) -> None:
        """Release video encoders; safe to call more than once."""
        if self._closed:
            return
        for writer in self._writers:
            writer.release()
        self._writers.clear()
        self._closed = True

    def _draw_status(self, image: np.ndarray, row: dict, dimension: str) -> None:
        status = _status(row, "status_2d" if dimension == "2D" else "status_3d")
        valid = status.lower() in ("valid", "model_estimate")
        color = (40, 230, 80) if valid else ((150, 150, 150) if status.lower() == "unknown" else (40, 150, 240))
        cv2.putText(image, f"{dimension}: {status}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
        cv2.putText(image, "CFR preview | host reception time", (6, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (185, 185, 185), 1, cv2.LINE_AA)
        if dimension == "3D":
            cv2.putText(image, "model: assumed intrinsics | no scene gaze", (6, 47),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (175, 175, 175), 1, cv2.LINE_AA)
        frame = row.get("frame")
        timestamp = _number(row.get("timestamp_s"))
        time_text = f"t={timestamp:.3f}s" if timestamp is not None else "t=unknown"
        cv2.putText(image, f"frame={frame if frame is not None else 'unknown'} {time_text}",
                    (6, self.height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (210, 210, 210), 1, cv2.LINE_AA)

    def _draw_ellipse(self, image: np.ndarray, row: dict) -> None:
        if _status(row, "status_2d").lower() != "valid":
            return
        x, y = _number(row.get("pupil_x_px")), _number(row.get("pupil_y_px"))
        axis0 = _number(row.get("ellipse_axis0_px"))
        axis1 = _number(row.get("ellipse_axis1_px"))
        angle = _number(row.get("ellipse_angle_deg"))
        if None in (x, y, axis0, axis1, angle) or axis0 <= 0 or axis1 <= 0:
            return
        cv2.ellipse(image, (round(x), round(y)),
                    (max(1, round(axis0 / 2)), max(1, round(axis1 / 2))),
                    angle, 0, 360, (0, 255, 80), 2, cv2.LINE_AA)
        cv2.circle(image, (round(x), round(y)), 2, (0, 255, 80), -1, cv2.LINE_AA)

    def _draw_model(self, panel: np.ndarray, eye_image: np.ndarray, row: dict) -> None:
        """Draw the eye crop and orthographic sphere/pupil views in a 960x540 panel.

        Only ``model_estimate`` rows with complete finite geometry show a sphere,
        pupil disk, or local normal arrows. These arrows are local model directions,
        not scene gaze. Sphere center, sphere radius, circle center, and pupil radius
        are all drawn in model units without mixing distinct sphere centers.
        """
        status = _status(row, "status_3d").lower()
        values = {name: _number(row.get(name)) for name in (
            "sphere_x", "sphere_y", "sphere_z", "sphere_radius",
            "circle_center_x", "circle_center_y", "circle_center_z",
            "pupil_radius_model", "normal_x", "normal_y", "normal_z",
        )}
        geometry_ok = all(value is not None for value in values.values())
        geometry_ok = geometry_ok and values["sphere_radius"] > 0 and values["pupil_radius_model"] > 0
        show_model = status == "model_estimate" and geometry_ok
        color = (75, 230, 90) if show_model else (135, 135, 135)
        cv2.putText(panel, "Model preview | assumed intrinsics | no scene gaze", (18, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (220, 220, 220), 1, cv2.LINE_AA)

        # Left side: enlarged source eye crop, with its 2D decision status.
        eye_h, eye_w = eye_image.shape[:2]
        target = (440, 330)
        resized = cv2.resize(eye_image, target, interpolation=cv2.INTER_NEAREST)
        x0, y0 = 18, 86
        panel[y0:y0 + target[1], x0:x0 + target[0]] = resized
        cv2.rectangle(panel, (x0, y0), (x0 + target[0], y0 + target[1]), (90, 90, 90), 1)
        cv2.putText(panel, f"Eye crop | {eye_w} x {eye_h} px | 2D: {_status(row, 'status_2d')}",
                    (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA)

        detection_confidence = _number(row.get("confidence_3d"))
        model_confidence = _number(row.get("model_confidence"))
        confidence_text = (f"3D detection quality: {detection_confidence:.3f}" if detection_confidence is not None
                           else "3D detection quality: n/a")
        confidence_text += (f"   internal model confidence: {model_confidence:.3f}" if model_confidence is not None
                            else "   internal model confidence: n/a")
        cv2.putText(panel, confidence_text, (18, 472), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (205, 205, 205), 1, cv2.LINE_AA)
        cv2.putText(panel, f"3D status: {_status(row, 'status_3d')}", (18, 504),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        if not show_model:
            cv2.putText(panel, "Model geometry unavailable for this status", (485, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
            cv2.putText(panel, "No sphere or direction is inferred.", (485, 178),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            return

        center = np.array([values[f"sphere_{axis}"] for axis in "xyz"], dtype=float)
        sphere_radius = values["sphere_radius"]
        circle_center = np.array([values[f"circle_center_{axis}"] for axis in "xyz"], dtype=float)
        pupil_radius = values["pupil_radius_model"]
        normal = np.array([values[f"normal_{axis}"] for axis in "xyz"], dtype=float)
        normal_length = np.linalg.norm(normal)
        if normal_length <= 1e-12:
            cv2.putText(panel, "Model geometry unavailable: zero normal", (485, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (135, 135, 135), 1, cv2.LINE_AA)
            return
        normal /= normal_length

        # Orthographic XY and XZ panels use a shared model-unit scale. The
        # pupil disk is drawn in each plane as a projected circle, with its
        # radius foreshortened by the omitted normal component.
        views = [("XY view: +X right, +Y down", 580, (0, 1, 2)),
                 ("XZ view: +Z up on plot", 820, (0, 2, 1))]
        scale = 76.0 / sphere_radius
        for title, cx, (ix, iy, iz) in views:
            cy = 280
            radius_px = max(2, int(round(sphere_radius * scale)))
            cv2.putText(panel, title, (cx - 98, 78), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (220, 220, 220), 1, cv2.LINE_AA)
            # Orthographic sphere wireframe: silhouette plus latitude and
            # longitude ellipses, all sharing this one sphere center.
            cv2.ellipse(panel, (cx, cy), (radius_px, radius_px), 0, 0, 360,
                        (110, 110, 110), 1, cv2.LINE_AA)
            for fraction in (-0.65, -0.32, 0.32, 0.65):
                ring_y = cy - int(round(fraction * radius_px))
                ring_rx = max(1, int(round(radius_px * math.sqrt(max(0.0, 1.0 - fraction * fraction)))))
                cv2.ellipse(panel, (cx, ring_y), (ring_rx, max(1, int(round(radius_px * 0.13)))),
                            0, 0, 360, (75, 75, 75), 1, cv2.LINE_AA)
            for fraction in (-0.72, -0.36, 0.36, 0.72):
                ring_rx = max(1, int(round(radius_px * abs(fraction))))
                cv2.ellipse(panel, (cx, cy), (ring_rx, radius_px), 0, 0, 360,
                            (75, 75, 75), 1, cv2.LINE_AA)
            offset = circle_center - center
            disk_x = cx + int(round(offset[ix] * scale))
            vertical_sign = 1 if iy == 1 else -1
            disk_y = cy + vertical_sign * int(round(offset[iy] * scale))
            reference = np.array([1., 0., 0.]) if abs(normal[0]) < .9 else np.array([0., 1., 0.])
            tangent = np.cross(normal, reference)
            tangent /= np.linalg.norm(tangent)
            bitangent = np.cross(normal, tangent)
            angles = np.linspace(0, 2 * np.pi, 65)
            disk = offset[:, None] + pupil_radius * (tangent[:, None] * np.cos(angles) + bitangent[:, None] * np.sin(angles))
            points = np.stack((cx + disk[ix] * scale, cy + vertical_sign * disk[iy] * scale), axis=1)
            cv2.polylines(panel, [np.round(points).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            cv2.circle(panel, (disk_x, disk_y), 3, color, -1, cv2.LINE_AA)
            # A short local normal arrow starts at the pupil-circle center.
            arrow = max(8, int(round(sphere_radius * 0.38 * scale)))
            end_x = disk_x + int(round(normal[ix] * arrow))
            end_y = disk_y + vertical_sign * int(round(normal[iy] * arrow))
            cv2.arrowedLine(panel, (disk_x, disk_y), (end_x, end_y), color, 2,
                            cv2.LINE_AA, tipLength=0.22)
            cv2.putText(panel, f"sphere r={sphere_radius:.3g} model units", (cx - 30, 405),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
            cv2.putText(panel, f"pupil r={pupil_radius:.3g} model units", (cx - 30, 428),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        cv2.putText(panel, "Wireframe indicates sphere projection; arrows show local normal only.",
                    (478, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

    @staticmethod
    def _is_low_quality(row: dict) -> bool:
        status2 = _status(row, "status_2d").lower()
        status3 = _status(row, "status_3d").lower()
        c2, c3 = _number(row.get("confidence_2d")), _number(row.get("confidence_3d"))
        return status2 != "valid" or status3 not in ("model_estimate", "not_requested", "unknown") or (c2 is not None and c2 < 0.5)

    def _save_sample(self, image: np.ndarray, row: dict, label: str) -> None:
        frame = row.get("frame")
        safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label)
        suffix = f"_frame_{frame}" if frame is not None else ""
        path = self._sample_dir / f"{safe_label}{suffix}.png"
        write_image(path, image)


def write_plots(rows: list[dict], output_dir: Path) -> None:
    """Generate English-labeled offline diagnostic charts using Matplotlib Agg.

    Writes confidence-over-time, timestamp-interval, yaw/pitch, and sphere-drift
    PNGs. Missing/None/NaN values are left as gaps. If rows contain a NumPy
    grayscale image under ``gray`` or ``sample_image``, up to 14 time-stratified
    and three low-quality examples are also written as a contact sheet.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    times = np.array([_number(row.get("timestamp_s")) if _number(row.get("timestamp_s")) is not None else np.nan
                      for row in rows], dtype=float)
    frames = np.array([_number(row.get("frame")) if _number(row.get("frame")) is not None else np.nan
                       for row in rows], dtype=float)
    x = np.where(np.isfinite(times), times, frames)

    def series(name: str) -> np.ndarray:
        return np.array([_number(row.get(name)) if _number(row.get(name)) is not None else np.nan
                         for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, series("confidence_2d"), label="2D confidence", linewidth=0.9)
    ax.plot(x, series("confidence_3d"), label="3D detection confidence", linewidth=0.9)
    ax.plot(x, series("model_confidence"), label="Internal model confidence", linewidth=0.9)
    ax.set(title="Detection and model confidence over time", xlabel="Timestamp / frame fallback", ylabel="Reported confidence")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "confidence_over_time.png", dpi=140)
    plt.close(fig)

    intervals = np.diff(times)
    intervals[~np.isfinite(intervals)] = np.nan
    interval_x = times[1:] if len(times) > 1 else np.array([])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(interval_x, intervals, linewidth=0.9, color="tab:purple")
    ax.set(title="Adjacent timestamp intervals", xlabel="Timestamp (s)", ylabel="Interval (s)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "timestamp_intervals.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    yaw, pitch = series("model_yaw_deg"), series("model_pitch_deg")
    accepted = np.array([_status(row, "status_3d") == "model_estimate" for row in rows])
    good = np.isfinite(yaw) & np.isfinite(pitch) & accepted
    if good.any():
        points = ax.scatter(yaw[good], pitch[good], c=x[good], s=12, cmap="viridis", alpha=0.8)
        fig.colorbar(points, ax=ax, label="Timestamp / frame fallback")
    ax.set(title="Model yaw and pitch", xlabel="Model yaw (deg)", ylabel="Model pitch (deg)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "model_yaw_pitch.png", dpi=140)
    plt.close(fig)

    sx, sy, sz = series("sphere_x"), series("sphere_y"), series("sphere_z")
    valid_sphere = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz) & accepted
    drift = np.full(len(rows), np.nan)
    if valid_sphere.any():
        first = np.flatnonzero(valid_sphere)[0]
        drift[valid_sphere] = np.sqrt((sx[valid_sphere] - sx[first]) ** 2 +
                                      (sy[valid_sphere] - sy[first]) ** 2 +
                                      (sz[valid_sphere] - sz[first]) ** 2)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, drift, linewidth=0.9, color="tab:orange")
    ax.set(title="Sphere-center drift from first valid sample", xlabel="Timestamp / frame fallback", ylabel="Distance (model units)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "sphere_drift.png", dpi=140)
    plt.close(fig)
    _write_model_3d_overview(rows, out, plt)
    _write_contact_sheet(out, plt)


def _write_model_3d_overview(rows: list[dict], output_dir: Path, plt: Any) -> None:
    """Plot a reference sphere plus sampled local normals for accepted models.

    The reference sphere is one median sphere only. Individual accepted sphere
    centers are shown as points, while normals start at their own circle centers;
    this avoids drawing every moving sphere's wireframe on one misleading surface.
    """
    accepted = []
    for row in rows:
        if _status(row, "status_3d").lower() != "model_estimate":
            continue
        values = [_number(row.get(f"sphere_{axis}")) for axis in "xyz"]
        radius = _number(row.get("sphere_radius"))
        circle = [_number(row.get(f"circle_center_{axis}")) for axis in "xyz"]
        normal = [_number(row.get(f"normal_{axis}")) for axis in "xyz"]
        if None in values or radius is None or radius <= 0 or None in circle or None in normal:
            continue
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            continue
        accepted.append((np.asarray(values, dtype=float), radius,
                         np.asarray(circle, dtype=float), np.asarray(normal, dtype=float) / norm))
    if not accepted:
        return
    centers = np.asarray([item[0] for item in accepted])
    radii = np.asarray([item[1] for item in accepted])
    circle_centers = np.asarray([item[2] for item in accepted])
    normals = np.asarray([item[3] for item in accepted])
    center = np.median(centers, axis=0)
    radius = float(np.median(radii))
    span = max(radius * 1.35, float(np.max(np.abs(centers - center))) + radius * 0.2)
    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 15)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_wireframe(xs, ys, zs, rstride=2, cstride=2, color="0.65", alpha=0.45,
                      linewidth=0.45, label="median reference sphere")
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=8, color="tab:orange",
               alpha=0.55, label="accepted sphere centers")
    step = max(1, len(accepted) // 35)
    arrow_len = radius * 0.55
    for start, direction in zip(circle_centers[::step], normals[::step]):
        end = start + direction * arrow_len
        ax.quiver(start[0], start[1], start[2], direction[0], direction[1], direction[2],
                  length=arrow_len, normalize=True, color="tab:green", linewidth=0.8,
                  arrow_length_ratio=0.18)
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Accepted model geometry: reference sphere and sampled local normals")
    ax.set_xlabel("X (model units)")
    ax.set_ylabel("Y (model units)")
    ax.set_zlabel("Z (model units)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "model_geometry_3d.png", dpi=140)
    plt.close(fig)


def _write_contact_sheet(output_dir: Path, plt: Any) -> None:
    """Make a contact sheet directly from the already-written ``samples/*.png``."""
    sample_dir = output_dir / "samples"
    paths = sorted(sample_dir.glob("*.png"))
    if not paths:
        return
    # Keep the time-stratified samples first, then include low-quality samples.
    time_paths = [path for path in paths if path.name.startswith("time_")]
    other_paths = [path for path in paths if path not in time_paths]
    paths = (time_paths[:14] + other_paths[:3])[:17]
    cols = min(4, len(paths))
    rows_n = math.ceil(len(paths) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3 * cols, 2.6 * rows_n), squeeze=False)
    for ax, path in zip(axes.flat, paths):
        try:
            image = plt.imread(path)
        except (OSError, ValueError):
            ax.axis("off")
            continue
        ax.imshow(image, cmap="gray")
        ax.set_title(path.stem, fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(paths):]:
        ax.axis("off")
    fig.suptitle("Eye-crop diagnostic samples (no scene view)")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_contact_sheet.png", dpi=140)
    plt.close(fig)


def write_summary(rows: list[dict], audit: dict, config: dict, metadata: dict,
                  output_dir: Path) -> dict:
    """Write and return a JSON-safe summary of diagnostic inputs and caveats.

    This optional helper is intended to be called by the processing thread once
    it has assembled rows, recording audit data, configuration, and metadata.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamps = [_number(row.get("timestamp_s")) for row in rows]
    valid_times = [value for value in timestamps if value is not None]
    result = {
        "row_count": len(rows),
        "timestamp_range_s": [min(valid_times), max(valid_times)] if valid_times else None,
        "status_2d_counts": _count_status(rows, "status_2d"),
        "status_3d_counts": _count_status(rows, "status_3d"),
        "confidence_note": "Reported detector/model confidence is not accuracy.",
        "time_basis": "Host reception/pipeline timestamp; not camera exposure time.",
        "geometry_note": "Assumed intrinsics; generic x/z,y/z model projection; not anatomical reconstruction; no scene gaze.",
        "blink_note": "No true blink labels are inferred by diagnostics.",
        "audit": audit,
        "config": config,
        "metadata": metadata,
    }
    safe = _clean_json(result)
    path = out / "diagnostics_summary.json"
    path.write_text(json.dumps(safe, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return safe


def _count_status(rows: list[dict], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = _status(row, field)
        counts[status] = counts.get(status, 0) + 1
    return counts
