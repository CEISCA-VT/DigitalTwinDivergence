"""Audit TerraSentia conventions and evaluate fixed causal position-source variants.

All variants and the 30-s alignment prefix are declared together. No winner is
selected on held-out outcomes, and no post-prefix GNSS enters a source estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from DigitalTwin.analysis import aifarms_terrasentia_phase2 as adapter
from DigitalTwin.analysis import terrasentia_loso_calibrated_physics as physics
from DigitalTwin.analysis import revision_task_validation as audit
from scripts import revision_terrasentia_position_trial as trial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_second_platform_resolution"
PREFIX_S = 30.
MODELS = ("native_gyro_z", "native_mounted_gyro", "imu_attitude", "wheel_yaw")
SOURCES = {
    "dataset": "https://github.com/jrcuaranv/terrasentia-dataset",
    "calibration": "https://github.com/jrcuaranv/terrasentia-dataset/blob/main/sensor_parameters.txt",
    "rtk_list": "https://github.com/jrcuaranv/terrasentia-dataset/blob/main/RTK_data_sequences.txt",
    "frame_question": "https://github.com/jrcuaranv/terrasentia-dataset/issues/3",
}


def mounted_rotation():
    # Provider's robot-IMU -> left-camera rotation, then optical -> FLU body.
    camera_from_imu = np.array([[-.118051884740142, -.991715886014659, -.050629575699013],
        [.044898991662278, .045603162098676, -.997950115063029],
        [.991991851305751, -.120083108857007, .039143504061662]])
    body_from_camera = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    rotation = body_from_camera @ camera_from_imu
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-6):
        raise ValueError("Invalid documented mounting rotation")
    return rotation


def prefix_register(t, xy, reference_t, reference_xy, prefix_s=PREFIX_S):
    """Rigid frame initialization using GNSS received in the prefix only."""
    use = (reference_t >= t[0]) & (reference_t <= prefix_s)
    rt, target = reference_t[use], reference_xy[use]
    if len(rt) < 10:
        raise ValueError("Insufficient prefix fixes")
    source = np.column_stack([np.interp(rt, t, xy[:, k]) for k in (0, 1)])
    centered = source - source.mean(axis=0)
    if np.linalg.norm(centered, axis=1).max() < .5:
        raise ValueError("Prefix motion insufficient for heading initialization")
    u, _, vt = np.linalg.svd(centered.T @ (target - target.mean(axis=0)))
    d = np.eye(2)
    d[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ d @ vt
    # Anchor at the last prefix fix, not a fitted translation using future fixes.
    result = (xy - source[-1]) @ rotation + target[-1]
    return result, dict(prefix_fixes=len(rt), last_fix_s=float(rt[-1]),
        rotation_deg=float(np.rad2deg(np.arctan2(rotation[0, 1], rotation[0, 0]))),
        source_prefix_displacement_m=float(np.linalg.norm(source[-1] - source[0])))


def native_angle(frame, rate):
    """Integrate on the monotone sensor clock, publish at recorded bag arrival."""
    stamps = frame.timestamp_ns.to_numpy(np.int64)
    if not np.all(np.diff(stamps) > 0):
        raise ValueError("Sensor timestamp order invalid")
    time = (stamps - stamps[0]) / 1e9
    return cumulative_trapezoid(rate, time, initial=0.)


def source_variants(frames, prepared):
    imu, motors = frames["imu"], frames["motors"]
    start = max(int(frames[k].bag_timestamp_ns.min()) for k in ("imu", "motors", "reference_ekf"))
    gps = adapter.local_enu_from_gps(frames["gps"])
    gps = gps[gps.rtk_valid & (gps.bag_timestamp_ns >= start)]
    origin = int(gps.bag_timestamp_ns.iloc[0])
    t = prepared.time_s.to_numpy()
    grid = origin + np.rint(t * 1e9).astype(np.int64)
    vector = imu[["angular_velocity." + k for k in "xyz"]].to_numpy(float)
    mounted = (vector @ mounted_rotation().T)[:, 2]
    attitude = np.unwrap(adapter.quat_to_yaw(*(imu["orientation." + k].to_numpy() for k in "xyzw")))
    left = motors[["front_left.linear_speed", "back_left.linear_speed"]].mean(axis=1).to_numpy()
    right = motors[["front_right.linear_speed", "back_right.linear_speed"]].mean(axis=1).to_numpy()
    angles = {
        "native_gyro_z": (imu, native_angle(imu, vector[:, 2])),
        "native_mounted_gyro": (imu, native_angle(imu, mounted)),
        "imu_attitude": (imu, attitude),
        "wheel_yaw": (motors, native_angle(motors, (right - left) / .26)),
    }
    ref_t = (gps.bag_timestamp_ns.to_numpy(np.int64) - origin) / 1e9
    ref_xy = gps[["east_m", "north_m"]].to_numpy()
    result, records = {}, []
    speed = prepared.forward_motor_speed_mps.to_numpy()
    for model, (stream, angle) in angles.items():
        held, valid = trial.sample_hold(stream.bag_timestamp_ns.to_numpy(np.int64), angle, grid, 150_000_000)
        theta = held - held[0]
        dt = np.diff(t)
        midpoint = .5 * (theta[:-1] + theta[1:])
        velocity = .5 * (speed[:-1] + speed[1:])
        xy = np.column_stack([np.r_[0., np.cumsum(velocity * np.cos(midpoint) * dt)],
                              np.r_[0., np.cumsum(velocity * np.sin(midpoint) * dt)]])
        xy, registration = prefix_register(t, xy, ref_t, ref_xy)
        trace = pd.DataFrame(dict(time_s=t, x_T_m=xy[:, 0], y_T_m=xy[:, 1]))
        inputs = prepared.copy()
        inputs["source_valid"] &= valid
        result[model] = (inputs, trace)
        records.append(dict(model=model, **registration))
    # Motor scale checked against independent GNSS speed (diagnostic, not fitted).
    gt_speed = np.hypot(gps.speed_east, gps.speed_north).to_numpy()
    motor_at_gps = np.interp(ref_t, t, speed)
    moving = gt_speed > .3
    diagnostics = dict(moving_motor_to_gnss_speed_median=float(np.median(motor_at_gps[moving] / gt_speed[moving])),
        imu_clock_duration_s=float((imu.timestamp_ns.iloc[-1] - imu.timestamp_ns.iloc[0]) / 1e9),
        bag_clock_duration_s=float((imu.bag_timestamp_ns.iloc[-1] - imu.bag_timestamp_ns.iloc[0]) / 1e9),
        imu_header_bag_offset_s=float((imu.bag_timestamp_ns.iloc[0] - imu.timestamp_ns.iloc[0]) / 1e9),
        mounting_yaw_projection=mounted_rotation()[2].tolist())
    return result, records, diagnostics


def main():
    if (OUT / "manifest.json").exists():
        raise ValueError("Preserve completed audit")
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(models=MODELS, prefix_s=PREFIX_S, source_rate_hz=10,
        source="motor mean speed and native-integrated gyro, mounted gyro, IMU attitude, or wheel yaw",
        frame_initialization="proper planar rotation and one GNSS anchor from first 30s only; no scaling",
        prediction="no GNSS measurements after initialization; held-state receiver",
        scoring="queries >=40s plus service horizon; world-frame displacement or current position; no heading truth claimed",
        processing_ms=100, conditions=dict(ideal=[10, 0], practical=[5, 50], degraded=[2, 200]),
        selection="all four predeclared variants reported; no test-outcome selection",
        sensor_extrinsics_note="body optical-axis conversion assumes forward-facing camera; projected rotation is audited, not silently substituted",
        references=SOURCES)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    rows, sources, registrations, conventions = [], [], [], []
    for sequence in physics.SEQUENCES:
        folder = ROOT / "public_datasets/aifarms/processed" / sequence
        frames = adapter.load_sequence(folder)
        prepared = trial.prepare(sequence)
        variants, reg, diag = source_variants(frames, prepared)
        registrations.extend(dict(sequence=sequence, **r) for r in reg)
        conventions.append(dict(sequence=sequence, **diag))
        for model, (inputs, trace) in variants.items():
            selected = inputs.time_s >= 40
            error = np.hypot(trace.x_T_m[selected] - inputs.rtk_east_m[selected],
                             trace.y_T_m[selected] - inputs.rtk_north_m[selected])
            sources.append(dict(sequence=sequence, model=model, position_rmse_m=float(np.sqrt(np.mean(error**2)))))
            trace.to_csv(OUT / f"trajectory_{model}_{sequence}.csv", index=False)
            # Shift the existing evaluator's 30-s warm-up to 40s. Both source and
            # reference clocks shift equally; packet ages and phase are unchanged.
            scored_inputs, scored_trace = inputs.copy(), trace.copy()
            scored_inputs["time_s"] -= 10.
            scored_trace["time_s"] -= 10.
            for service in physics.SERVICES:
                for condition, rate, delay in (("ideal", 10, 0), ("practical", 5, 50), ("degraded", 2, 200)):
                    rows.append(dict(sequence=sequence, model=model, service=service["service"], condition=condition,
                        **trial.position_contract(scored_inputs, scored_trace, service["horizon_s"], service["pos_tol_m"],
                                                   service["aoi_limit_s"], rate, delay, 100)))
        print(sequence, flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "position_contracts.csv", index=False)
    pd.DataFrame(sources).to_csv(OUT / "source_metrics.csv", index=False)
    pd.DataFrame(registrations).to_csv(OUT / "prefix_registrations.csv", index=False)
    pd.DataFrame(conventions).to_json(OUT / "conventions.json", orient="records", indent=2)
    per.groupby(["model", "condition", "service"], as_index=False).agg(qualified=("qualified", "sum"),
        mean_joint=("joint_satisfaction", "mean")).to_csv(OUT / "summary.csv", index=False)
    audit.audit_ugv(OUT)
    inputs = [p for name in physics.SEQUENCES for p in
        (ROOT / "public_datasets/aifarms/processed" / name).glob("*.csv")]
    manifest = dict(status="complete", recordings=5, models=MODELS, service_rows=len(per),
        code_sha256=audit.digest(__file__), protocol_sha256=audit.digest(OUT / "protocol.json"),
        input_sha256={str(p.relative_to(ROOT)): audit.digest(p) for p in inputs}, manuscript_changed=False)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
