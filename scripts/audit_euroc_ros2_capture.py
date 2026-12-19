"""Check an OpenVINS ROS 2 replay capture before evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def audit(csv_path: Path) -> dict:
    metadata = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != metadata["pose_messages"] or not rows:
        raise ValueError("CSV count does not match capture metadata")
    stamps = [int(row["sensor_timestamp_ns"]) for row in rows]
    ready = [int(row["ready_timestamp_ns"]) for row in rows]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Estimator sensor timestamps are not strictly increasing")
    if any(b < a for a, b in zip(ready, ready[1:])):
        raise ValueError("Pose release times run backward")
    if any(r < s for s, r in zip(stamps, ready)):
        raise ValueError("Pose is marked available before its sensor timestamp")
    if stamps[0] < metadata["first_sensor_ns"] or stamps[-1] > metadata["last_sensor_ns"]:
        raise ValueError("Pose timestamp lies outside the replayed sensor interval")
    latency_ms = [(r - s) / 1e6 for s, r in zip(stamps, ready)]
    return {
        "poses": len(rows),
        "replayed_sensor_span_s": (metadata["last_sensor_ns"] - metadata["first_sensor_ns"]) / 1e9,
        "pose_span_s": (stamps[-1] - stamps[0]) / 1e9,
        "first_pose_after_start_s": (stamps[0] - metadata["first_sensor_ns"]) / 1e9,
        "median_pose_latency_ms": median(latency_ms),
        "p95_pose_latency_ms": percentile(latency_ms, .95),
        "max_pose_latency_ms": max(latency_ms),
        "max_publish_lag_ms": metadata["max_publish_lag_ms"],
        "ground_truth_subscription": metadata["ground_truth_subscription"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.csv), indent=2))
