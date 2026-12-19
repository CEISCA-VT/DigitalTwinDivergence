"""Replay raw EuRoC stereo/IMU at 1x and capture OpenVINS pose release times.

Run inside the same ROS 2 environment as the OpenVINS subscriber. This script
never opens reference data. The callback time is a conservative observation of
when a pose was available to another ROS subscriber on this host.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import itertools
import json
from pathlib import Path
import time


def read_events(flight: Path):
    mav = flight / "mav0"
    streams = []
    for camera in ("cam0", "cam1"):
        with (mav / camera / "data.csv").open(newline="") as handle:
            rows = list(csv.reader(handle))
        streams.append(iter([(int(row[0]), camera, mav / camera / "data" / row[1])
                             for row in rows[1:]]))
    with (mav / "imu0" / "data.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    streams.append(((int(row[0]), "imu", tuple(map(float, row[1:7])))
                    for row in rows[1:]))
    return heapq.merge(*streams)


def dataset_time(anchor_sensor_ns: int, anchor_monotonic_ns: int,
                 now_monotonic_ns: int) -> int:
    return anchor_sensor_ns + now_monotonic_ns - anchor_monotonic_ns


def stamp(message, timestamp_ns: int) -> None:
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(timestamp_ns, 10**9)


def select_pose_topic(topics: list[tuple[str, list[str]]]) -> str:
    matches = [name for name, types in topics
               if name.endswith("/poseimu") and
               "geometry_msgs/msg/PoseWithCovarianceStamped" in types]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one OpenVINS poseimu publisher; found {matches}; topics={topics}")
    return matches[0]


def run(flight: Path, output: Path, max_seconds: float | None) -> None:
    import cv2
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import Image, Imu
    import threading

    if output.exists():
        raise ValueError(f"Output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    events = read_events(flight)
    first = next(events)
    anchor_sensor = first[0]
    rclpy.init()
    node = rclpy.create_node("euroc_replay_capture")
    imu_pub = node.create_publisher(Imu, "/imu0", 20)
    cam_pub = {cam: node.create_publisher(Image, f"/{cam}/image_raw", 20)
               for cam in ("cam0", "cam1")}
    poses = []
    anchor = None

    def on_pose(message: PoseWithCovarianceStamped) -> None:
        sensor_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        ready_ns = dataset_time(anchor_sensor, anchor, time.monotonic_ns())
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        poses.append((sensor_ns, ready_ns, p.x, p.y, p.z, q.x, q.y, q.z, q.w))

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    worker = threading.Thread(target=executor.spin, daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 30
        while (imu_pub.get_subscription_count() == 0 or
               any(pub.get_subscription_count() == 0 for pub in cam_pub.values())):
            if time.monotonic() > deadline:
                raise RuntimeError("OpenVINS did not subscribe to all three sensor topics")
            time.sleep(.1)
        pose_topic = select_pose_topic(node.get_topic_names_and_types())
        pose_sub = node.create_subscription(PoseWithCovarianceStamped, pose_topic, on_pose, 100)
        print(f"Capturing {pose_topic}; sensor subscribers connected", flush=True)
        anchor = time.monotonic_ns() + 100_000_000
        last_sensor, sent, max_lag_ns = anchor_sensor, 0, 0
        for timestamp_ns, kind, payload in itertools.chain([first], events):
            if max_seconds is not None and timestamp_ns - anchor_sensor > max_seconds * 1e9:
                break
            due = anchor + timestamp_ns - anchor_sensor
            remaining = due - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining / 1e9)
            max_lag_ns = max(max_lag_ns, time.monotonic_ns() - due)
            if kind == "imu":
                message = Imu()
                stamp(message, timestamp_ns)
                message.header.frame_id = "imu0"
                (message.angular_velocity.x, message.angular_velocity.y,
                 message.angular_velocity.z, message.linear_acceleration.x,
                 message.linear_acceleration.y, message.linear_acceleration.z) = payload
                imu_pub.publish(message)
            else:
                pixels = cv2.imread(str(payload), cv2.IMREAD_GRAYSCALE)
                if pixels is None:
                    raise FileNotFoundError(payload)
                message = Image()
                stamp(message, timestamp_ns)
                message.header.frame_id = kind
                message.height, message.width = pixels.shape
                message.encoding = "mono8"
                message.is_bigendian = 0
                message.step = message.width
                message.data = pixels.tobytes()
                cam_pub[kind].publish(message)
            sent += 1
            last_sensor = timestamp_ns
        time.sleep(3)
        ordered = sorted(poses, key=lambda row: row[0])
        if ordered and ordered[0][1] < ordered[0][0]:
            raise ValueError("First estimator pose predates its sensor timestamp")
        if any(b[0] <= a[0] or b[1] < a[1] or b[1] < b[0]
               for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Noncausal or duplicate estimator timestamps")
        if not ordered:
            raise ValueError(f"No poses received on {pose_topic}; discovered topics: "
                             f"{node.get_topic_names_and_types()}")
        with output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("sensor_timestamp_ns", "ready_timestamp_ns", "px", "py", "pz",
                             "qx", "qy", "qz", "qw"))
            writer.writerows(ordered)
        (output.with_suffix(".json")).write_text(json.dumps({
            "flight": flight.name, "sensor_messages": sent, "pose_messages": len(ordered),
            "first_sensor_ns": anchor_sensor, "last_sensor_ns": last_sensor,
            "max_publish_lag_ms": max_lag_ns / 1e6,
            "timing_capture": "monotonic ROS callback mapped to 1x dataset clock",
            "ground_truth_subscription": "none"}, indent=2) + "\n")
        print(f"Captured {len(ordered)} poses from {sent} sensor messages", flush=True)
    finally:
        executor.shutdown(timeout_sec=10)
        worker.join(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    run(args.flight, args.output, args.max_seconds)
