import csv
import io
import tempfile
import unittest
from pathlib import Path

from eyetrack.recording import (
    FrameRecord,
    audit_index,
    read_index,
    read_jpeg,
    relative_host_time_s,
    write_image,
)


FIELDS = ["frame", "offset_bytes", "size_bytes", "host_batch_us", "camera_pts_ticks"]


class RecordingTests(unittest.TestCase):
    def write_index(self, directory: Path, rows, fields=FIELDS):
        path = directory / "eye-frames.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    def test_reads_integer_index_and_allows_unknown_pts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_index(Path(temp), [[1, 0, 4, 10_000, -1], [2, 4, 5, 18_000, 22]])
            records = read_index(path)
        self.assertEqual(records, [
            FrameRecord(1, 0, 4, 10_000, -1), FrameRecord(2, 4, 5, 18_000, 22)
        ])
        self.assertAlmostEqual(relative_host_time_s(records[1], records[0].host_batch_us), 0.008)

    def test_rejects_missing_columns_and_non_integer_values(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ValueError, "missing required field"):
                read_index(self.write_index(directory, [], FIELDS[:-1]))
            with self.assertRaisesRegex(ValueError, "host_batch_us.*integer"):
                read_index(self.write_index(directory, [[1, 0, 4, "1.5", 0]]))

    def test_rejects_bad_frame_range_size_and_time_order(self):
        cases = [
            ([[0, 0, 4, 1, 0]], "frame must be a positive"),
            ([[1, -1, 4, 1, 0]], "offset_bytes must be non-negative"),
            ([[1, 0, 0, 1, 0]], "size_bytes must be positive"),
            ([[1, 0, 4, 1, 0], [1, 4, 4, 2, 0]], "frame must be strictly increasing"),
            ([[1, 0, 4, 2, 0], [2, 4, 4, 1, 0]], "timestamps decreasing"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            for rows, message in cases:
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        read_index(self.write_index(Path(temp), rows))

    def test_duplicate_host_batch_timestamp_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_index(Path(temp), [[1, 0, 4, 100, 1], [2, 4, 4, 100, 2]])
            records = read_index(path)
        self.assertEqual(records[0].host_batch_us, records[1].host_batch_us)
        self.assertEqual(relative_host_time_s(records[1], 100), 0)

    def test_read_jpeg_validates_short_reads_and_markers(self):
        payload = b"\xff\xd8abc\xff\xd9"
        record = FrameRecord(1, 3, len(payload), 1, -1)
        self.assertEqual(read_jpeg(io.BytesIO(b"xxx" + payload), record), payload)
        with self.assertRaisesRegex(EOFError, "short read"):
            read_jpeg(io.BytesIO(b"\xff\xd8"), FrameRecord(1, 0, 8, 1, 0))
        with self.assertRaisesRegex(ValueError, "SOI"):
            read_jpeg(io.BytesIO(b"nope"), FrameRecord(1, 0, 4, 1, 0))
        with self.assertRaisesRegex(ValueError, "EOI"):
            read_jpeg(io.BytesIO(b"\xff\xd8ab\x00\x00"), FrameRecord(1, 0, 6, 1, 0))

    def test_audit_reports_gaps_timing_and_unknown_pts(self):
        records = [
            FrameRecord(1, 0, 4, 1_000_000, -1),
            FrameRecord(3, 6, 4, 1_010_000, 2),
            FrameRecord(4, 10, 4, 1_030_000, -1),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "eye.mjpeg"
            path.write_bytes(b"x" * 15)
            audit = audit_index(records, path)
        self.assertEqual(audit["byte_gaps"], [{"start_bytes": 4, "end_bytes": 6, "size_bytes": 2}])
        self.assertEqual(audit["frame_gaps"][0]["missing_frames"], 1)
        self.assertEqual(audit["missing_frame_count"], 1)
        self.assertEqual(audit["unknown_pts_count"], 2)
        self.assertAlmostEqual(audit["interval_seconds"]["median"], 0.015)
        self.assertAlmostEqual(audit["interval_seconds"]["max"], 0.02)
        self.assertAlmostEqual(audit["frequency_hz"], 1 / 0.015)
        self.assertIn("not exposure time", audit["relative_time_basis"])

    def test_audit_marks_byte_ranges_past_eof(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "eye.mjpeg"
            path.write_bytes(b"x" * 2)
            audit = audit_index([FrameRecord(1, 0, 4, 1, -1)], path)
        self.assertEqual(audit["out_of_range_count"], 1)

    def test_write_image_writes_what_opencv_writes_under_any_path(self):
        import cv2
        import numpy as np
        image = np.random.default_rng(5).integers(0, 256, (60, 80, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, quality in (("plain.jpg", None), ("plain-q92.jpg", 92), ("plain.png", None)):
                settings = [cv2.IMWRITE_JPEG_QUALITY, quality] if quality is not None else []
                cv2.imwrite(str(directory / f"opencv-{name}"), image, settings)
                write_image(directory / f"own-{name}", image, quality)
                self.assertEqual((directory / f"own-{name}").read_bytes(), (directory / f"opencv-{name}").read_bytes(), name)
            # The same bytes under a path with characters outside the ANSI code page, where cv2.imwrite writes nothing.
            far = directory / "中文 目录" / "更深 一层"
            far.mkdir(parents=True)
            write_image(far / "own.jpg", image, 92)
            self.assertEqual((far / "own.jpg").read_bytes(), (directory / "own-plain-q92.jpg").read_bytes())


if __name__ == "__main__":
    unittest.main()
