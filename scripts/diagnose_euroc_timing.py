"""Diagnose EuRoC source-processing delay without changing the locked evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import euroc_data as data
from DigitalTwin.analysis import euroc_evaluate as evaluate
from DigitalTwin.analysis import euroc_train as train


def diagnose(prepared: Path, bank: Path | None, output: Path) -> None:
    if bank is None:
        config = data.load_json(data.ROOT / "configs/euroc_study.json")
        tasks = [dict(test=flight, seed=None) for flight in data.FLIGHTS]
    else:
        config = evaluate.validate_bank(bank, prepared)
        tasks = train.tasks()
    if output.exists():
        raise ValueError(f"Use a fresh output directory: {output}")

    rows = []
    for task in tasks:
        flight = task["test"]
        train.validate_prepared(prepared, flight)
        sensor = train.sensor_data(prepared, flight)
        stamps = sensor["timestamp_ns"]
        with np.load(prepared / flight / "reference.npz") as bundle:
            reference = {name: bundle[name] for name in bundle.files}
        if bank is None:
            initial = np.array(data.load_json(prepared / flight / "initial_pose.json")["pose"])
            pose = train.rollout(sensor["delta"], np.zeros((len(stamps), 6)),
                                 np.ones(6), initial, sensor["features"][:, 0])
            inference = np.zeros(len(stamps))
            model = "baseline_pose"
        else:
            with np.load(bank / f"test-{flight}__seed-{task['seed']}" / "trajectory.npz") as bundle:
                pose = bundle["pose"].copy()
                inference = bundle["inference_elapsed_s"].copy()
            model = "pose"

        timing = {
            "locked_serial_100ms_floor": train.availability(
                stamps, sensor["frontend_elapsed_s"], inference, config),
            "measured_serial_no_floor": train.availability(
                stamps, sensor["frontend_elapsed_s"], inference,
                dict(config, minimum_frontend_compute_ms=0)),
            "immediate_source_upper_bound": stamps,
        }
        for timing_name, ready in timing.items():
            source = dict(timestamp_ns=stamps, availability_ns=ready, pose=pose,
                          sensor_valid=sensor["sensor_valid"])
            for service in config["contracts"]:
                for condition in config["delivery"]:
                    metrics = evaluate.service_metrics(
                        source, reference, stamps, service, condition,
                        "hold", 0, config, 0, "pose")
                    rows.append(dict(flight=flight, seed=task["seed"], model=model,
                        timing=timing_name, service=service["name"],
                        condition=condition["name"],
                        source_ready_age_median_s=float(np.median((ready - stamps) / 1e9)),
                        source_ready_age_end_s=float((ready[-1] - stamps[-1]) / 1e9),
                        frontend_median_ms=float(np.median(sensor["frontend_elapsed_s"]) * 1000),
                        frontend_p95_ms=float(np.quantile(sensor["frontend_elapsed_s"], .95) * 1000),
                        **metrics))

    output.mkdir(parents=True)
    csv = output / "timing_diagnostic.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    data.save_json(output / "manifest.json", dict(
        schema="euroc_timing_diagnostic_v1", status="complete",
        source="audited trained bank" if bank is not None else "prepared uncorrected baseline",
        locked_contract_sha256=data.digest(data.ROOT / "configs/euroc_study.json"),
        bank_audit_sha256=data.digest(bank / "full_audit.json") if bank is not None else None,
        diagnostics="The no-floor and immediate-source settings are post-hoc sensitivity checks, not replacement primary results.",
        artifact_sha256=data.digest(csv)))
    print(f"Wrote {len(rows)} diagnostic rows to {csv}")
    summary = pd.DataFrame(rows).groupby(["timing", "condition"])[
        ["physical_satisfaction", "freshness_satisfaction", "joint_satisfaction"]].mean()
    print(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=data.ROOT / "results/euroc_prepared_aligned")
    parser.add_argument("--bank", type=Path, help="Complete audited trained bank; omit for the uncorrected baseline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.prepared, args.bank, args.output)
