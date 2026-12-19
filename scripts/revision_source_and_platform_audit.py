"""Isolate the saved GNSS-aided source from a sensor-only rollout; audit references."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import revision_task_validation as task
from DigitalTwin.analysis import service_timing_budget_study as base

ROOT = base.ROOT
OUT = ROOT / "results/revision_source_platform_audit"


def sensor_only_rollout(a):
    """Use corrected sensor velocities and an initial pose; no later reference/GNSS."""
    result = {k: v.copy() for k, v in a.items()}
    t = a["time_s"]
    dt = np.diff(t)
    v = (a["corrected_v_mps"][:-1] + a["corrected_v_mps"][1:]) / 2
    w = (a["corrected_omega_radps"][:-1] + a["corrected_omega_radps"][1:]) / 2
    change = w * dt
    theta = a["estimate_heading_rad"][0] + np.r_[0., np.cumsum(change)]
    midpoint = theta[:-1] + change / 2
    result["estimate_heading_rad"] = base.wrap(theta)
    result["estimate_east_m"] = a["estimate_east_m"][0] + np.r_[0., np.cumsum(v * np.cos(midpoint) * dt)]
    result["estimate_north_m"] = a["estimate_north_m"][0] + np.r_[0., np.cumsum(v * np.sin(midpoint) * dt)]
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(replay.DEFAULT_BANK.read_text(encoding="utf-8"))
    entries = [e for e in manifest["trajectories"] if e["role"] == "outer_test"]
    source_rows, services, measurements = [], [], []
    for entry in entries:
        a = replay.load_entry(entry)
        for name, variant in (("saved_gnss_aided_source", a), ("sensor_only_rollout", sensor_only_rollout(a))):
            use = a["time_s"] >= 30
            position = np.hypot(variant["estimate_east_m"][use] - a["gt_east_m"][use],
                                variant["estimate_north_m"][use] - a["gt_north_m"][use])
            source_rows.append(dict(sequence=entry["target"], seed=entry["seed"], source=name,
                position_rmse_m=float(np.sqrt(np.mean(position ** 2))), p95_position_error_m=float(np.quantile(position, .95))))
            q = replay.query_clock(a["time_s"], "asynchronous")
            for condition, (rate, delay) in zip(("ideal", "practical", "degraded"), replay.CONDITIONS):
                pose, age, valid = replay.receiver_pose(variant, q, rate, delay, 100, "hold")
                for service in base.SERVICES:
                    values = replay.service_metrics(variant, q, pose, age, valid, service, rate, delay, 100, "hold")
                    services.append(dict(sequence=entry["target"], seed=entry["seed"], source=name,
                                         condition=condition, service=service["service"], **values))
        if entry["seed"] == 42:
            for device in ("F9P", "OEM7"):
                gnss, audit = task.load_gnss(entry["target"], entry, a, device)
                if len(gnss["time"]):
                    reference = replay.reference_pose(a, gnss["time"])
                    error = np.hypot(gnss["east"] - reference[:, 0], gnss["north"] - reference[:, 1])
                    audit.update(position_error_median_m=float(np.median(error)),
                                 position_error_p95_m=float(np.quantile(error, .95)),
                                 position_error_over_2m_fraction=float((error > 2).mean()))
                measurements.append(dict(device=device, **audit))
    runs = pd.DataFrame(source_rows)
    runs.to_csv(OUT / "source_per_run.csv", index=False)
    runs.groupby(["sequence", "source"], as_index=False)[["position_rmse_m", "p95_position_error_m"]].mean().to_csv(
        OUT / "source_per_sequence.csv", index=False)
    per = pd.DataFrame(services)
    per.to_csv(OUT / "service_per_run.csv", index=False)
    keys = ["sequence", "source", "condition", "service"]
    values = list(per.select_dtypes(include="number").columns.difference(["seed"]))
    seq = per.groupby(keys, as_index=False)[values].mean()
    seq["qualified"] = ((seq.observable_fraction >= .95) & (seq.joint_satisfaction >= .8)).astype(int)
    seq.to_csv(OUT / "service_per_sequence.csv", index=False)
    seq.groupby(["source", "condition", "service"], as_index=False).agg(
        qualified=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean")
    ).to_csv(OUT / "service_summary.csv", index=False)
    pd.DataFrame(measurements).to_csv(OUT / "gnss_measurement_audit.csv", index=False)
    terrasentia = []
    for folder in sorted((ROOT / "public_datasets/aifarms/processed").iterdir()):
        path = folder / "extraction_manifest.json"
        if not path.exists():
            continue
        metadata = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.read_csv(folder / "reference_ekf.csv", usecols=["timestamp_s"])
        terrasentia.append(dict(sequence=folder.name, reference_note=metadata["reference_note"],
            reference_rows=len(frame), median_reference_interval_s=float(frame.timestamp_s.diff().median()),
            independence_established=False, extraction_manifest_sha256=task.digest(path),
            decision="available for estimator-agreement study, not independent physical-reference validation"))
    pd.DataFrame(terrasentia).to_csv(OUT / "terrasentia_reference_audit.csv", index=False)
    ugv = pd.read_csv(ROOT / "results/revision_task_validation_final/ugv01_audit.csv")
    ugv["query_budget_s"] = ugv.median_interval_s
    ugv["timing_uncertainty_adjusted_age_budget_s"] = 1. - .1 - ugv.query_budget_s - ugv.sync_uncertainty_s
    ugv["can_support_positive_age_budget_under_1s_deadline"] = ugv.timing_uncertainty_adjusted_age_budget_s > 0
    ugv.to_csv(OUT / "ugv01_alert_budget_audit.csv", index=False)
    proof = {"status": "complete", "source_manifest_sha256": task.digest(replay.DEFAULT_BANK),
             "source_code_sha256": task.digest(__file__),
             "source_path_evidence": ["i2nav_v2_full_loso.run_one calls original.evaluate_predictions",
                 "i2nav_loso_ablation.evaluate_predictions includes robust GNSS measurement updates"],
             "comparison": "same learned corrected speed/yaw; saved GNSS-aided estimate versus sensor-only midpoint rollout",
             "diagnostic_gnss_errors": "reference used only to evaluate GNSS errors after causal registration; not for choosing fixes",
             "terrasentia": "five local EKF references; no independent reference established",
             "ugv_budget": "median query interval is descriptive, not a guaranteed maximum; worst gaps only tighten these budgets",
             "manuscript_changed": False}
    (OUT / "manifest.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
