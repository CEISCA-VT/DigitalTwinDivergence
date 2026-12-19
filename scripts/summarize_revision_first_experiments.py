"""Audit and summarize the first resubmission experiments after replay completes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis.revision_application_timing import DEFAULT_OUT, ROOT


def paired_change(frame, value, first, second, keys, draws=5000):
    left = frame.query(first).set_index(keys)[value]
    right = frame.query(second).set_index(keys)[value]
    if not left.index.equals(right.index):
        right = right.reindex(left.index)
    if left.isna().any() or right.isna().any():
        raise ValueError("Incomplete paired comparison")
    difference = (right - left).groupby(level="sequence").mean().to_numpy()
    indices = np.random.default_rng(20261216).integers(0, len(difference), (draws, len(difference)))
    low, high = np.quantile(difference[indices].mean(axis=1), [.025, .975])
    return dict(mean_change=float(difference.mean()), ci_low=float(low), ci_high=float(high),
                physical_recordings=len(difference))


def main(out=DEFAULT_OUT):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Full run is required")
    timing = pd.read_csv(out / "timing_per_sequence.csv")
    app = pd.read_csv(out / "application_per_sequence.csv")
    if not timing.seeds.eq(3).all() or not app.seeds.eq(3).all():
        raise ValueError("Expected three seeds per recording and setting")
    if timing.sequence.nunique() != 10 or app.sequence.nunique() != 10:
        raise ValueError("Expected ten physical recordings")
    if timing.duplicated(["sequence", "condition", "latency_ms", "query_mode", "receiver", "service"]).any():
        raise ValueError("Duplicate timing cells")
    baseline = timing.query("latency_ms == 0 and query_mode == 'aligned' and receiver == 'hold'")
    old = pd.read_csv(ROOT / "results/doubly_nested_causal_loso_slurm/service_evidence/sequence_service_case_ledger.csv")
    comparisons = []
    for condition in ("ideal", "practical", "degraded"):
        new = baseline[baseline.condition.eq(condition)].set_index(["sequence", "service"])
        prior = old.set_index(["sequence", "service"]).reindex(new.index)
        changes = int((new.qualified != prior[f"{condition}_qualified"]).sum())
        comparisons.append(dict(condition=condition, qualification_changes_vs_original=changes,
                                largest_joint_fraction_difference=float(np.abs(
                                    new.joint_satisfaction - prior[f"{condition}_joint_satisfaction"]).max())))
        if changes:
            raise AssertionError("Baseline labels do not reproduce the saved causal ledger")
    if int(app.boundary_certificate_violations.sum()) != 0:
        raise AssertionError("Geometric zone certificate violated")
    paired = []
    keys = ["sequence", "service"]
    for condition in ("ideal", "practical", "degraded"):
        subset = timing[timing.condition.eq(condition)]
        for label, first, second in (
            ("query_phase", "latency_ms == 0 and query_mode == 'aligned' and receiver == 'hold'",
             "latency_ms == 0 and query_mode == 'asynchronous' and receiver == 'hold'"),
            ("processing_100ms", "latency_ms == 0 and query_mode == 'asynchronous' and receiver == 'hold'",
             "latency_ms == 100 and query_mode == 'asynchronous' and receiver == 'hold'"),
            ("receiver_prediction", "latency_ms == 100 and query_mode == 'asynchronous' and receiver == 'hold'",
             "latency_ms == 100 and query_mode == 'asynchronous' and receiver == 'constant_velocity'")):
            paired.append(dict(condition=condition, comparison=label,
                               **paired_change(subset, "joint_satisfaction", first, second, keys)))
    pd.DataFrame(paired).to_csv(out / "paired_sequence_bootstrap.csv", index=False)
    qualified = timing.groupby(["condition", "latency_ms", "query_mode", "receiver"], as_index=False).agg(
        qualified_cases=("qualified", "sum"), median_longest_failure_s=("max_failure_episode_s", "median"))
    qualified.to_csv(out / "all_service_qualification_counts.csv", index=False)
    application_rows = []
    for width, g in app.groupby("zone_width_m"):
        for passed, sub in g.groupby("qualified"):
            application_rows.append(dict(zone_width_m=width, contract_qualified=int(passed),
                settings=len(sub), physical_recordings=sub.sequence.nunique(),
                mean_zone_accuracy=float(sub.application_zone_accuracy.mean()),
                fraction_settings_with_zone_accuracy_at_least_95pct=float((sub.application_zone_accuracy >= .95).mean())))
    pd.DataFrame(application_rows).to_csv(out / "contract_application_association.csv", index=False)
    # Keep the most useful comparisons short enough to inspect directly.
    table = qualified.query("receiver == 'hold' and query_mode in ['aligned', 'asynchronous', 'dense20ms']")
    table = table[table.latency_ms.isin([0, 100])]
    app_view = app.query("zone_width_m == 5 and query_mode == 'asynchronous' and latency_ms == 100")
    app_view = app_view.groupby(["condition", "receiver"], as_index=False).agg(
        mean_zone_accuracy=("application_zone_accuracy", "mean"),
        mean_joint_satisfaction=("task_joint_satisfaction", "mean"),
        mean_reference_transitions=("reference_transitions", "mean"),
        mean_missed_transitions=("missed_transitions", "mean"))
    lines = ["# Audited findings", "", "## Baseline reproduction", "",
             "All 120 baseline sequence-service-delivery qualification labels match the saved causal study.",
             "The common endpoint omits the final two native samples, causing only the recorded small fraction differences.",
             "All settings average three seeds within each of ten recordings.", "",
             "## Qualified cases out of 40", "", "```text", table.to_string(index=False), "```", "",
             "## Zone-monitoring outcomes", "",
             "5-m virtual zones, asynchronous queries, 100-ms processing latency. Means give each recording equal weight.",
             "", "```text", app_view.to_string(index=False), "```", "",
             "The application tests an actual downstream zone decision on replayed data, but its virtual map and task",
             "requirements still need application grounding. Success here alone does not settle the reviewer's",
             "request for application-based justification of the original contract thresholds.", "",
             "The boundary certificate has zero violations across all evaluated runs and configurations.",
             "Matched, missed and unmatched event counts are available in the per-run outputs.", "",
             "## Paired uncertainty", "",
             "paired_sequence_bootstrap.csv reports changes in mean joint satisfaction with 95% percentile",
             "bootstrap intervals from 5,000 resamples of ten whole recordings. Services, timing settings and",
             "model seeds are not treated as independent recordings."]
    (out / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    audit = dict(status="PASS", baseline_comparisons=comparisons, recordings=10, seeds_per_recording=3,
                 boundary_certificate_violations=0, timing_cells=len(timing), application_cells=len(app))
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(table.to_string(index=False))
    print(app_view.to_string(index=False))


if __name__ == "__main__":
    main()
