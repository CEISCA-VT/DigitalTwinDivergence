"""Position-only second-platform trial with causal input sampling and four-to-one calibration."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import aifarms_terrasentia_phase2 as adapter
from DigitalTwin.analysis import terrasentia_loso_calibrated_physics as physics
from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import service_timing_budget_study as base
from DigitalTwin.analysis import revision_task_validation as task

ROOT = base.ROOT
OUT = ROOT / "results/revision_terrasentia_position_trial_final"


def sample_hold(stamps, values, grid, maximum_age_ns):
    finite = np.isfinite(values) if values.ndim == 1 else np.isfinite(values).all(axis=1)
    stamps, values = stamps[finite], values[finite]
    if not len(stamps):
        raise ValueError("No finite source packets")
    order = np.argsort(stamps, kind="stable")
    stamps, values = stamps[order], values[order]
    pointer = np.searchsorted(stamps, grid, side="right") - 1
    index = np.maximum(pointer, 0)
    valid = (pointer >= 0) & (grid - stamps[index] <= maximum_age_ns)
    held = values[index].copy()
    held[pointer < 0] = 0.
    return held, valid


def prepare(sequence):
    folder = ROOT / "public_datasets/aifarms/processed" / sequence
    frames = adapter.load_sequence(folder)
    gps = adapter.local_enu_from_gps(frames["gps"])
    gps = gps[gps.rtk_valid].sort_values("bag_timestamp_ns")
    first = max(int(frames[k].bag_timestamp_ns.min()) for k in ("imu", "motors", "reference_ekf"))
    gps = gps[gps.bag_timestamp_ns >= first]
    start = int(gps.bag_timestamp_ns.iloc[0])
    stop = min(int(frames[k].bag_timestamp_ns.max()) for k in ("imu", "motors", "gps"))
    grid = np.arange(start, stop, 100_000_000, dtype=np.int64)
    motors = frames["motors"]
    motor, motor_ok = sample_hold(motors.bag_timestamp_ns.to_numpy(np.int64),
        motors[["front_left.linear_speed", "back_left.linear_speed", "front_right.linear_speed", "back_right.linear_speed"]].to_numpy(float),
        grid, 150_000_000)
    imu = frames["imu"]
    yaw, imu_ok = sample_hold(imu.bag_timestamp_ns.to_numpy(np.int64), imu["angular_velocity.z"].to_numpy(float), grid, 150_000_000)
    reference = frames["reference_ekf"].sort_values("bag_timestamp_ns")
    initial = reference[reference.bag_timestamp_ns <= start].iloc[-1]
    heading = float(adapter.quat_to_yaw(*(np.array([initial[f"pose.pose.orientation.{k}"]]) for k in ("x", "y", "z", "w")))[0])
    gt_time = gps.bag_timestamp_ns.to_numpy(np.int64)
    after = np.searchsorted(gt_time, grid, side="left").clip(1, len(gt_time) - 1)
    reference_ok = (gt_time[after] - gt_time[after - 1] <= 350_000_000)
    frame = pd.DataFrame(dict(time_s=(grid - start) / 1e9,
        rtk_east_m=np.interp(grid - start, gt_time - start, gps.east_m),
        rtk_north_m=np.interp(grid - start, gt_time - start, gps.north_m),
        reference_heading_rad=np.full(len(grid), heading), forward_motor_speed_mps=np.mean(motor, axis=1),
        imu_yaw_rate_radps=yaw, reference_valid=reference_ok, source_valid=motor_ok & imu_ok))
    if not reference_ok.all():
        raise ValueError("Calibration must not interpolate across GNSS gaps beyond the fixed quality limit")
    return frame


def position_contract(frame, trajectory, horizon, tolerance, age_limit, rate, network_ms, processing_ms):
    t = frame.time_s.to_numpy()
    q = replay.query_clock(t, "asynchronous")
    q = q[q >= 30 + horizon]
    source = np.arange(0, len(t), int(round(10 / rate)))
    arrivals = replay.ns(t[source]) + int(round((network_ms + processing_ms) * 1e6))

    def selected(query):
        pointer = np.searchsorted(arrivals, replay.ns(query), side="right") - 1
        index = source[np.maximum(pointer, 0)]
        valid = (pointer >= 0) & frame.source_valid.to_numpy()[index]
        return index, valid

    current, valid = selected(q)
    pred = trajectory[["x_T_m", "y_T_m"]].to_numpy()
    ref = frame[["rtk_east_m", "rtk_north_m"]].to_numpy()
    truth_now = np.column_stack([np.interp(q, t, ref[:, k]) for k in (0, 1)])
    estimate = pred[current]
    if horizon:
        previous, old_valid = selected(q - horizon)
        truth_old = np.column_stack([np.interp(q - horizon, t, ref[:, k]) for k in (0, 1)])
        truth_now -= truth_old
        estimate = estimate - pred[previous]
        valid &= old_valid
    error = np.linalg.norm(estimate - truth_now, axis=1)
    age = (replay.ns(q) - replay.ns(t[current])) / 1e9
    physical, fresh = error <= tolerance, age <= age_limit + 1e-12
    joint = physical & fresh
    observed = bool(valid.any())
    values = dict(coverage=float(valid.mean()), physical_satisfaction=float(physical[valid].mean()) if observed else np.nan,
        freshness_satisfaction=float(fresh[valid].mean()) if observed else np.nan,
        joint_satisfaction=float(joint[valid].mean()) if observed else np.nan,
        max_position_error_m=float(error[valid].max()) if observed else np.nan)
    values.update(replay.failure_metrics(q, ~joint, valid, t[-1] - .1))
    values["qualified"] = int(values["coverage"] >= .95 and values["joint_satisfaction"] >= .8)
    return values


def main():
    if (OUT / "manifest.json").exists():
        raise ValueError("Preserve the completed position trial")
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(source="nominal and four-to-one calibrated encoder/IMU deterministic physics",
        positions="separate full_gps GNSS stream, reported horizontal accuracy <= 0.05m; not fused EKF positions",
        heading="fused-EKF heading used only for initialization; not a scored quantity",
        clock="bag arrival times; source inputs sampled causally; reference interpolated for evaluation only",
        gaps_s=dict(source_max_age=.15, reference_max_gap=.35),
        parameters=dict(bounds=physics.PARAMETER_BOUNDS, criterion="existing sequence-balanced Huber position objective"),
        seed_handling="deterministic source, no artificial model-seed replication", processing_ms=[0, 100],
        local_metric="world-frame displacement error, no reference heading needed",
        task="position fidelity and delivery recovery; geofence alert adequacy not established by this trial",
        provenance="motor linear_speed and body-z yaw interpreted as reported; separate sensor semantic verification remains required")
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    data = {s: prepare(s) for s in physics.SEQUENCES}
    metrics, rows, fitted = [], [], []
    for held, frame in data.items():
        training = {name: f for name, f in data.items() if name != held}
        parameters, fit = physics.fit_parameters(training)
        fitted.append(dict(held_out=held, training=list(training), parameters=parameters.tolist(), **fit))
        frame.to_csv(OUT / f"inputs_{held}.csv", index=False)
        for model, values in (("nominal", np.array([1., 1., 0.])), ("calibrated_loso", parameters)):
            trajectory = physics.propagate(frame, values, model)
            trajectory.to_csv(OUT / f"trajectory_{model}_{held}.csv", index=False)
            error = np.hypot(trajectory.x_T_m - frame.rtk_east_m, trajectory.y_T_m - frame.rtk_north_m)
            metrics.append(dict(sequence=held, model=model, position_rmse_m=float(np.sqrt(np.mean(error ** 2))),
                                position_p95_m=float(np.quantile(error, .95))))
            for service in physics.SERVICES:
                for condition, (rate, delay) in zip(("ideal", "practical", "degraded"), replay.CONDITIONS):
                    for processing in (0, 100):
                        rows.append(dict(sequence=held, model=model, service=service["service"],
                            condition=condition, processing_ms=processing,
                            **position_contract(frame, trajectory, service["horizon_s"], service["pos_tol_m"],
                                                service["aoi_limit_s"], rate, delay, processing)))
        print(held, flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "position_contracts.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "source_metrics.csv", index=False)
    (OUT / "fit_provenance.json").write_text(json.dumps(fitted, indent=2) + "\n", encoding="utf-8")
    per.groupby(["model", "condition", "processing_ms", "service"], as_index=False).agg(
        qualified=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        mean_observable=("coverage", "mean")).to_csv(OUT / "summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", physical_recordings=5,
        rows=len(per), code_sha256=task.digest(__file__), protocol_sha256=task.digest(OUT / "protocol.json"),
        upstream_code_sha256={str(Path(m.__file__).relative_to(ROOT)): task.digest(m.__file__) for m in (physics, adapter)},
        input_sha256={str(p.relative_to(ROOT)): task.digest(p) for folder in
            (ROOT / "public_datasets/aifarms/processed").iterdir() for p in folder.glob("*.csv")},
        manuscript_changed=False), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    main()
