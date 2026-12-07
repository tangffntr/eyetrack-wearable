"""CSV-indexed MJPEG access and host-receive-time recording audit.

Relative time is ``(host_batch_us - first_host_batch_us) / 1e6`` seconds.
It is the host's receive-batch time, not camera exposure time.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import cv2


_REQUIRED_COLUMNS = (
    "frame",
    "offset_bytes",
    "size_bytes",
    "host_batch_us",
    "camera_pts_ticks",
)


@dataclass(frozen=True)
class FrameRecord:
    frame: int
    offset_bytes: int
    size_bytes: int
    host_batch_us: int
    camera_pts_ticks: int

def relative_host_time_s(record: FrameRecord, first_host_batch_us: int) -> float:
    """Return host receive time relative to the first timestamp, in seconds."""
    return (record.host_batch_us - first_host_batch_us) / 1_000_000


def read_index(path: str | Path) -> list[FrameRecord]:
    """Read and validate a frame-index CSV, reporting row-specific errors."""
    records: list[FrameRecord] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("index CSV is empty or has no header")
        missing = [name for name in _REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"index CSV missing required field(s): {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            values: dict[str, int] = {}
            for name in _REQUIRED_COLUMNS:
                raw = row.get(name)
                try:
                    if raw is None or not raw.strip():
                        raise ValueError
                    # Reject decimal/scientific forms; the index schema is integer-only.
                    value = int(raw, 10)
                except ValueError:
                    raise ValueError(f"row {row_number}: field {name!r} must be an integer, got {raw!r}") from None
                values[name] = value

            record = FrameRecord(**values)
            if record.frame <= 0:
                raise ValueError(f"row {row_number}: frame must be a positive integer")
            if record.offset_bytes < 0:
                raise ValueError(f"row {row_number}: offset_bytes must be non-negative")
            if record.size_bytes <= 0:
                raise ValueError(f"row {row_number}: size_bytes must be positive")
            if records:
                previous = records[-1]
                if record.frame <= previous.frame:
                    raise ValueError(f"row {row_number}: frame must be strictly increasing (got {record.frame} after {previous.frame})")
                if record.host_batch_us < previous.host_batch_us:
                    raise ValueError(f"row {row_number}: host_batch_us timestamps decreasing; time must be nondecreasing")
            records.append(record)
    return records


def read_jpeg(handle: BinaryIO, record: FrameRecord) -> bytes:
    """Seek to a record's byte range and return it after strict JPEG boundary checks."""
    handle.seek(record.offset_bytes)
    data = handle.read(record.size_bytes)
    if len(data) != record.size_bytes:
        raise EOFError(
            f"short read for frame {record.frame}: expected {record.size_bytes} bytes, got {len(data)}"
        )
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError(f"frame {record.frame}: invalid JPEG SOI marker")
    if data[-2:] != b"\xff\xd9":
        raise ValueError(f"frame {record.frame}: invalid JPEG EOI marker")
    return data


def write_image(path: str | Path, image, quality: int | None = None) -> None:
    """Encode ``image`` to a picture file at ``path``, by its extension, and write it as bytes.

    OpenCV's own ``imwrite`` takes the path in the system's ANSI code page: with other characters in it (a Chinese
    folder name, for one) it returns False and writes nothing. The picture is encoded here with the same encoder and
    written by Python, which takes any path. ``quality`` is the JPEG quality in percent, 95 as in OpenCV when not given.
    """
    settings = [cv2.IMWRITE_JPEG_QUALITY, quality] if quality is not None else []
    encoded, data = cv2.imencode(Path(path).suffix, image, settings)
    if not encoded:
        raise ValueError(f"cannot encode a picture as {Path(path).suffix}: {path}")
    Path(path).write_bytes(data.tobytes())


def _percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = 0.95 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def audit_index(records: Iterable[FrameRecord], video_path: str | Path) -> dict:
    """Summarize indexed byte/frame gaps and host-receive timing against a video file.

    Byte gaps are unreferenced ranges between indexed records; out-of-range
    records include negative ranges or ranges extending past EOF. Timing values
    are seconds (intervals are based on host_batch_us), and frequency is Hz.
    """
    items = list(records)
    file_size = Path(video_path).stat().st_size
    byte_gaps: list[dict[str, int]] = []
    out_of_range: list[dict[str, int]] = []
    previous_end: int | None = None
    for rec in items:
        end = rec.offset_bytes + rec.size_bytes
        if rec.offset_bytes < 0 or end > file_size:
            out_of_range.append({"frame": rec.frame, "offset_bytes": rec.offset_bytes,
                                 "end_bytes": end, "file_size_bytes": file_size})
        if previous_end is not None and rec.offset_bytes > previous_end:
            byte_gaps.append({"start_bytes": previous_end, "end_bytes": rec.offset_bytes,
                              "size_bytes": rec.offset_bytes - previous_end})
        previous_end = end if previous_end is None else max(previous_end, end)

    frame_gaps: list[dict[str, int]] = []
    for before, after in zip(items, items[1:]):
        if after.frame - before.frame > 1:
            frame_gaps.append({"after_frame": before.frame, "before_frame": after.frame,
                               "missing_frames": after.frame - before.frame - 1})

    intervals = [(b.host_batch_us - a.host_batch_us) / 1_000_000
                 for a, b in zip(items, items[1:])]
    average_interval = sum(intervals) / len(intervals) if intervals else None
    return {
        "frame_count": len(items),
        "file_size_bytes": file_size,
        "byte_gaps": byte_gaps,
        "byte_gap_count": len(byte_gaps),
        "unreferenced_bytes_between_records": sum(gap["size_bytes"] for gap in byte_gaps),
        "out_of_range": out_of_range,
        "out_of_range_count": len(out_of_range),
        "frame_gaps": frame_gaps,
        "frame_gap_count": len(frame_gaps),
        "missing_frame_count": sum(gap["missing_frames"] for gap in frame_gaps),
        "unknown_pts_count": sum(rec.camera_pts_ticks == -1 for rec in items),
        "duplicate_host_timestamp_count": sum(dt == 0 for dt in intervals),
        "relative_time_basis": "host receive time: (host_batch_us - first_host_batch_us) / 1e6; not exposure time",
        "interval_seconds": {
            "median": _median(intervals),
            "p95": _percentile_95(intervals),
            "max": max(intervals) if intervals else None,
        },
        "frequency_hz": 1 / average_interval if average_interval else None,
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
