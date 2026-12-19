import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_euroc_ros2_capture import audit


class CaptureAuditTests(unittest.TestCase):
    def test_timing_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("sensor_timestamp_ns", "ready_timestamp_ns"))
                writer.writerow((100, 110))
                writer.writerow((200, 220))
            path.with_suffix(".json").write_text(json.dumps({
                "pose_messages": 2, "first_sensor_ns": 0,
                "last_sensor_ns": 300, "max_publish_lag_ms": 1,
                "ground_truth_subscription": "none"}))
            self.assertEqual(audit(path)["poses"], 2)

    def test_rejects_future_availability(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("sensor_timestamp_ns", "ready_timestamp_ns"))
                writer.writerow((100, 90))
            path.with_suffix(".json").write_text(json.dumps({
                "pose_messages": 1, "first_sensor_ns": 0,
                "last_sensor_ns": 300, "max_publish_lag_ms": 1,
                "ground_truth_subscription": "none"}))
            with self.assertRaisesRegex(ValueError, "before its sensor"):
                audit(path)


if __name__ == "__main__":
    unittest.main()
