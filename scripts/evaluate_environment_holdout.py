"""Evaluate screening only after a complete environment-excluded bank is audited."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import service_timing_budget_study as base
from DigitalTwin.analysis.service_evidence_from_bank import _scores, _source_path
from scripts.compare_structured_qualification import score as structured_score
from scripts.compare_surface_alternatives import cutoff


def trajectory_rows(entry, environment, latency_ms):
    path = _source_path(entry["trajectory"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Trajectory hash mismatch")
    data = base.load(path)
    features = base.motion_features(data)
    rows = []
    for service in base.SERVICES:
        for rate in base.RATES:
            for delay in base.DELAYS_MS:
                metrics = base.evaluate(data, service, rate, delay + latency_ms)
                prefix = base.evaluate(data, service, rate, delay + latency_ms,
                                       start_s=0., end_s=base.PREFIX_S)
                calibration = {f"calibration_{name}": prefix[name] for name in
                    ("coverage", "physical_satisfaction", "freshness_satisfaction", "joint_satisfaction")}
                rows.append(dict(outer_environment=environment, sequence=entry["target"], seed=entry["seed"],
                    source=str(path), **service, rate_hz=rate, interval_s=1/rate, delay_ms=delay,
                    **features, **metrics, **calibration))
    return rows


def fold_predictions(table, environment, held_sequences):
    train = table[~table.sequence.isin(held_sequences)]
    test = table[table.sequence.isin(held_sequences)]
    if set(train.sequence) & set(held_sequences) or set(test.sequence) != set(held_sequences):
        raise ValueError("Invalid held-out environment")

    def predict(fit, query):
        result = _scores(fit, query)
        for method in ("service_specific_logistic", "service_specific_tree"):
            block = query[["sequence", "service", "rate_hz", "delay_ms", "qualified"]].copy()
            block = block.rename(columns={"qualified": "actual_qualified"})
            block["method"] = method
            block["score"] = structured_score(fit, query, method)
            block["training_sequences"] = ";".join(sorted(fit.sequence.unique()))
            result = pd.concat([result, block], ignore_index=True)
        return result

    inner = []
    for sequence in sorted(train.sequence.unique()):
        inner.append(predict(train[train.sequence.ne(sequence)], train[train.sequence.eq(sequence)]))
    calibration = pd.concat(inner, ignore_index=True)
    calibration["role"] = "development"
    final = predict(train, test)
    final["role"] = "test"
    result = pd.concat([calibration, final], ignore_index=True)
    result["outer_environment"] = environment
    return result


def run(bank_path, out, latency_ms):
    manifest = json.loads(bank_path.read_text(encoding="utf-8"))
    if manifest.get("study") != "environment_holdout" or manifest.get("status") != "complete":
        raise ValueError("A complete audited 120-pipeline environment bank is required")
    entries = manifest["trajectories"]
    if len(entries) != 120 or manifest.get("verified_trajectories") != 120:
        raise ValueError("Expected 120 audited trajectories")
    out.mkdir(parents=True, exist_ok=True)
    all_predictions, run_rows = [], []
    for environment, held in manifest["environments"].items():
        selected = [e for e in entries if e["outer_environment"] == environment]
        for entry in selected:
            if set(entry["training"] + entry["validation"]) & set(held):
                raise AssertionError("Held environment leaked into source models")
        rows = []
        for entry in selected:
            rows.extend(trajectory_rows(entry, environment, latency_ms))
        runs = pd.DataFrame(rows)
        if not runs.groupby(["sequence", "service", "rate_hz", "delay_ms"]).size().eq(3).all():
            raise AssertionError("Expected three seeds per service-delivery cell")
        sequences = base.sequence_rows(runs)
        all_predictions.append(fold_predictions(sequences, environment, held))
        run_rows.append(runs)
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.concat(run_rows, ignore_index=True).to_csv(out / "per_run.csv", index=False)
    outputs = []
    for (environment, method), group in predictions.groupby(["outer_environment", "method"]):
        development = group[group.role.eq("development")]
        tests = group[group.role.eq("test")]
        for target in np.round(np.arange(.1, .51, .05), 2):
            threshold, achieved = cutoff(development.score.to_numpy(), target)
            for (sequence, service), test in tests.groupby(["sequence", "service"]):
                accept = test.score.ge(threshold)
                outputs.append(dict(environment=environment, sequence=sequence, service=service,
                    method=method, target_acceptance=target, development_acceptance=achieved,
                    cutoff=threshold, accepted=int(accept.sum()), false_qualified=int((accept & test.actual_qualified.eq(0)).sum()),
                    cells=len(test)))
    per = pd.DataFrame(outputs)
    per.to_csv(out / "heldout_counts.csv", index=False)
    summary = per.groupby(["environment", "method", "target_acceptance"], as_index=False)[
        ["accepted", "false_qualified", "cells"]].sum()
    summary["risk"] = summary.false_qualified / summary.accepted.replace(0, np.nan)
    summary["acceptance"] = summary.accepted / summary.cells
    summary.to_csv(out / "summary.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(dict(status="complete", processing_latency_ms=latency_ms,
        independent_transfer_units="four environment groups", training="held environment excluded from V1/V2, normalization and checkpoint selection",
        selection="inner leave-one-development-recording-out scores; no held-environment labels"), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=base.ROOT / "results/environment_holdout_evidence")
    parser.add_argument("--processing-latency-ms", type=float, default=100.)
    args = parser.parse_args()
    run(args.bank, args.output, args.processing_latency_ms)
