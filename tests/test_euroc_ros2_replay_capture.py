"""ROS-free checks for the EuRoC replay clock and file ordering."""
import csv
from pathlib import Path
import tempfile
import unittest

from scripts.euroc_ros2_replay_capture import dataset_time, read_events, select_pose_topic


class EuRoCReplayCaptureTests(unittest.TestCase):
    def test_pose_topic_can_be_namespaced(self):
        topics = [("/run_subscribe_msckf/poseimu", ["geometry_msgs/msg/PoseWithCovarianceStamped"]),
                  ("/posegt", ["geometry_msgs/msg/PoseStamped"])]
        self.assertEqual(select_pose_topic(topics), "/run_subscribe_msckf/poseimu")

    def test_clock_maps_callback_to_dataset_time(self):
        self.assertEqual(dataset_time(1_000_000_000, 500_000_000, 650_000_000),
                         1_150_000_000)

    def test_merge_uses_sensor_order_without_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "V2_01_easy"
            for camera in ("cam0", "cam1"):
                path = root / "mav0" / camera
                path.mkdir(parents=True)
                with (path / "data.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerows((("#timestamp", "filename"), (200, "200.png")))
            path = root / "mav0" / "imu0"
            path.mkdir(parents=True)
            with (path / "data.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows((("#timestamp", "wx", "wy", "wz", "ax", "ay", "az"),
                                  (100, 1, 2, 3, 4, 5, 6),
                                  (300, 7, 8, 9, 10, 11, 12)))
            events = list(read_events(root))
            self.assertEqual([event[0] for event in events], [100, 200, 200, 300])
            self.assertEqual([event[1] for event in events],
                             ["imu", "cam0", "cam1", "imu"])


if __name__ == "__main__":
    unittest.main()
