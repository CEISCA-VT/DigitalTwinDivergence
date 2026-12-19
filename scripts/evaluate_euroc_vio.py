"""Evaluate externally produced causal VIO poses under the frozen EuRoC contracts.

Input is one CSV per flight with sensor_timestamp_ns, ready_timestamp_ns,
px, py, pz, qx, qy, qz, qw. Ready timestamps must be on the dataset clock.
The source must be captured during causal playback, not reconstructed from
an offline smoothed trajectory or assigned measurement-time availability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from DigitalTwin.analysis import euroc_data as data
from DigitalTwin.analysis import euroc_evaluate as evaluate


COLUMNS = ("sensor_timestamp_ns", "ready_timestamp_ns", "px", "py", "pz", "qx", "qy", "qz", "qw")


def source_from_csv(csv: Path, prepared: Path, flight: str) -> tuple[dict, dict]:
    frame = pd.read_csv(csv)
    if not set(COLUMNS).issubset(frame.columns) or frame.empty:
        raise ValueError("Expected recorded VIO pose and sensor/ready timestamps")
    values = frame[list(COLUMNS)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite VIO output")
    stamp = frame.sensor_timestamp_ns.to_numpy(np.int64)
    ready = frame.ready_timestamp_ns.to_numpy(np.int64)
    if not np.all(np.diff(stamp) > 0) or not np.all(np.diff(ready) >= 0):
        raise ValueError("Estimator timestamps and release times must be ordered")
    if np.any(ready < stamp):
        raise ValueError("A source state cannot be available before its sensor timestamp")
    quat = frame[["qx", "qy", "qz", "qw"]].to_numpy(float)
    if np.max(np.abs(np.linalg.norm(quat, axis=1)-1.)) > .01:
        raise ValueError("Invalid orientation quaternion")
    with np.load(prepared / flight / "sensor_features.npz") as bundle:
        grid = bundle["timestamp_ns"]
    if len(grid) < 100:
        raise ValueError("Insufficient prepared flight support")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("Prepared source ticks must be ordered")
    # Use the first estimate produced within each source tick, without moving its timestamp backward.
    chosen = np.searchsorted(stamp, grid, side="left")
    safe = np.minimum(chosen, len(stamp)-1)
    tick_end = np.r_[grid[1:], grid[-1] + (grid[-1]-grid[-2])]
    matched = (chosen < len(stamp)) & (stamp[safe] < tick_end)
    if not matched.any() or np.any(np.diff(chosen[matched]) <= 0):
        raise ValueError("No unique 10-Hz VIO outputs")
    pose = np.repeat(np.eye(4)[None], len(grid), axis=0)
    pose[matched, :3, :3] = Rotation.from_quat(quat[chosen[matched]]).as_matrix()
    pose[matched, :3, 3] = frame[["px", "py", "pz"]].to_numpy(float)[chosen[matched]]
    with np.load(prepared / flight / "reference.npz") as bundle:
        reference = {name: bundle[name] for name in bundle.files}
    first = int(np.flatnonzero(matched)[0])
    initial, valid = data.interpolate_reference(reference["timestamp_ns"], reference["pose"],
        reference["valid_intervals"], stamp[chosen[first:first+1]])
    if not bool(valid[0]):
        raise ValueError("No reference support for the permitted single initial-pose alignment")
    alignment = initial[0] @ np.linalg.inv(pose[first])
    pose[matched] = alignment @ pose[matched]
    availability = np.full(len(grid), np.iinfo(np.int64).max//2, dtype=np.int64)
    availability[matched] = ready[chosen[matched]]
    source_stamps = grid.copy()
    source_stamps[matched] = stamp[chosen[matched]]
    if np.any(np.diff(source_stamps) <= 0):
        raise ValueError("Source timestamps must remain ordered after sampling")
    source = dict(timestamp_ns=source_stamps, availability_ns=availability, pose=pose,
        sensor_valid=matched)
    info = dict(flight=flight, source_csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
        input_rows=len(frame), prepared_source_rows=len(grid), matched_source_rows=int(matched.sum()),
        first_matched_timestamp_ns=int(stamp[chosen[first]]),
        matched_fraction=float(matched.mean()),
        sampling="first estimator output within each prepared 100-ms source interval; actual sensor and release timestamps retained",
        median_processing_s=float(np.median((ready[chosen[matched]]-stamp[chosen[matched]])/1e9)),
        p95_processing_s=float(np.quantile((ready[chosen[matched]]-stamp[chosen[matched]])/1e9, .95)),
        alignment="first available VIO pose to one reference body pose; no trajectory fit")
    return source, info


def run(input_dir: Path, prepared: Path, output: Path) -> None:
    if output.exists():
        raise ValueError("Use a fresh output directory")
    provenance = json.loads((input_dir / "provenance.json").read_text(encoding="utf-8"))
    required = ("estimator", "estimator_commit", "config_sha256", "timing_capture",
                "ground_truth_subscription", "replay_mode")
    if any(not provenance.get(key) for key in required) or provenance["ground_truth_subscription"] != "none":
        raise ValueError("Estimator provenance or reference-independence declaration missing")
    if provenance["replay_mode"] != "causal_realtime_1x":
        raise ValueError("Offline smoothing or accelerated playback cannot establish source availability")
    config = data.load_json(data.ROOT / "configs/euroc_study.json")
    output.mkdir(parents=True)
    rows, source_info = [], []
    for flight in data.FLIGHTS:
        csv = input_dir / f"{flight}.csv"
        source, info = source_from_csv(csv, prepared, flight)
        source_info.append(info)
        with np.load(prepared / flight / "reference.npz") as bundle:
            ref = {name: bundle[name] for name in bundle.files}
        t = source["timestamp_ns"]
        relative = np.arange(0, (int(t[-1])-int(t[0]))/1e9-.1, .1)
        for mode in config["query_modes"]:
            q = relative.copy()
            if mode == "asynchronous":
                q += np.random.default_rng(config["query_seed"]).uniform(0, .1, len(q))
            queries = int(t[0]) + np.rint(q*1e9).astype(np.int64)
            for shift in config["reference_shift_ms"]:
                for condition in config["delivery"]:
                    for service in config["contracts"]:
                        metrics = evaluate.service_metrics(source, ref, queries, service, condition,
                            "hold", 0, config, shift, "pose")
                        rows.append(dict(flight=flight, query_mode=mode, reference_shift_ms=shift,
                            condition=condition["name"], service=service["name"], **metrics))
    table = pd.DataFrame(rows)
    table.to_csv(output / "per_flight_metrics.csv", index=False)
    ledgers = []
    for (flight, mode, shift, service), part in table.groupby(["flight", "query_mode", "reference_shift_ms", "service"]):
        part = part.set_index("condition")
        for criterion in ("aggregate_outcome", "burst_outcome"):
            degraded, ideal = part.loc["degraded", criterion], part.loc["ideal", criterion]
            ledgers.append(dict(flight=flight, query_mode=mode, reference_shift_ms=shift, service=service,
                criterion=criterion, degraded=degraded, practical=part.loc["practical", criterion],
                ideal=ideal, classification=evaluate.ledger_category(degraded, ideal)))
    ledger = pd.DataFrame(ledgers)
    ledger.to_csv(output / "delivery_ledger.csv", index=False)
    ledger.loc[ledger.flight != "V1_01_easy"].to_csv(output / "delivery_ledger_without_V1_01.csv", index=False)
    manifest = dict(status="complete", provenance=provenance, source_info=source_info,
        contracts_sha256=data.digest(data.ROOT / "configs/euroc_study.json"),
        prepared="six audited Vicon-room flights", independent_unit="physical flight",
        output_sha256={name: data.digest(output / name) for name in (
            "per_flight_metrics.csv", "delivery_ledger.csv", "delivery_ledger_without_V1_01.csv")})
    data.save_json(output / "manifest.json", manifest)
    print(table.groupby(["query_mode", "condition", "service"]).aggregate_outcome.value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=data.ROOT / "results/euroc_prepared_aligned")
    parser.add_argument("--output", type=Path, default=data.ROOT / "results/euroc_openvins_evidence")
    args = parser.parse_args()
    run(args.input, args.prepared, args.output)
