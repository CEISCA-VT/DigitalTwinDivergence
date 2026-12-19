"""Summarize the predeclared alert task and timing revision without rerunning models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "results/revision_task_validation_final"
TIMING = ROOT / "results/revision_application_timing"
NETWORK = ROOT / "results/revision_network_load_sweep_async"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(task: Path, timing: Path, network: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve existing evidence")
    spec = json.loads((task / "task_specification.json").read_text(encoding="utf-8"))
    if spec["status"] != "locked_before_this_experiment":
        raise ValueError("Task contract was not locked")
    for folder in (task, timing, network):
        if json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["status"] != "complete":
            raise ValueError(f"Incomplete evidence: {folder}")

    cases = pd.read_csv(task / "task_per_sequence.csv")
    events = pd.read_csv(task / "alert_events_per_run.csv")
    cases = cases.loc[(cases.estimator == "gnss_corrected") &
                      (cases.query_mode == "asynchronous") &
                      (cases.latency_ms == 100) & (cases.receiver == "hold")].copy()
    events = events.loc[(events.estimator == "gnss_corrected") &
                        (events.query_mode == "asynchronous") &
                        (events.latency_ms == 100) & (events.receiver == "hold")].copy()
    if len(cases) != 30 or cases.groupby("condition").sequence.nunique().ne(10).any():
        raise ValueError("Expected ten physical recordings at each of three delivery points")
    if events.groupby(["sequence", "condition", "alert_policy", "seed"]).size().ne(10).any():
        raise ValueError("Expected ten predeclared boundaries for each seed and policy")
    alerts = events.groupby(["sequence", "condition", "alert_policy"], as_index=False).agg(
        entries=("entries", "sum"), missed_by_deadline=("missed_by_deadline", "sum"),
        right_censored_entries=("right_censored_entries", "sum"),
        mean_outside_zone_alert_fraction=("false_alert_fraction", "mean"))
    alerts["missed_fraction"] = alerts.missed_by_deadline / alerts.entries
    if alerts.entries.le(0).any():
        raise ValueError("At least one recording has no evaluable boundary crossing")
    merged = cases.merge(alerts, on=["sequence", "condition"], validate="one_to_many")
    merged = merged[["sequence", "condition", "alert_policy", "qualified",
                     "task_joint_satisfaction", "observable_fraction", "max_failure_episode_s",
                     "worst_seed_failure_burst_s", "entries", "missed_by_deadline",
                     "missed_fraction", "mean_outside_zone_alert_fraction", "right_censored_entries"]]
    output.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output / "application_per_recording.csv", index=False)
    application = merged.groupby(["condition", "alert_policy"], as_index=False).agg(
        qualified_recordings=("qualified", "sum"), zero_miss_recordings=("missed_by_deadline", lambda x: int((x == 0).sum())),
        entries=("entries", "sum"), misses=("missed_by_deadline", "sum"),
        mean_recording_miss_fraction=("missed_fraction", "mean"),
        median_longest_failure_s=("max_failure_episode_s", "median"),
        mean_outside_zone_alert_fraction=("mean_outside_zone_alert_fraction", "mean"))
    application.to_csv(output / "application_summary.csv", index=False)
    association = []
    for (condition, policy), group in merged.groupby(["condition", "alert_policy"]):
        association.append(dict(condition=condition, alert_policy=policy, recordings=len(group),
            spearman_joint_vs_miss_fraction=float(spearmanr(
                group.task_joint_satisfaction, group.missed_fraction).statistic),
            spearman_longest_failure_vs_miss_fraction=float(spearmanr(
                group.max_failure_episode_s, group.missed_fraction).statistic)))
    pd.DataFrame(association).to_csv(output / "application_association.csv", index=False)

    timing_cases = pd.read_csv(timing / "timing_per_sequence.csv")
    timing_cases = timing_cases.loc[(timing_cases.receiver == "hold") &
                                    (timing_cases.query_mode.isin(["aligned", "asynchronous"])) &
                                    (timing_cases.latency_ms.isin([0, 100]))]
    timing_summary = timing_cases.groupby(["query_mode", "latency_ms", "condition", "service"], as_index=False).agg(
        qualified_recordings=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        median_longest_failure_s=("max_failure_episode_s", "median"))
    if timing_summary.groupby(["query_mode", "latency_ms", "condition"]).size().ne(4).any():
        raise ValueError("Missing a service in the matched timing comparison")
    timing_summary.to_csv(output / "timing_protocol_comparison.csv", index=False)

    net_cases = pd.read_csv(network / "per_sequence.csv")
    net_cases = net_cases.loc[(net_cases.query_mode == "asynchronous") &
                              (net_cases.policy.isin(["fixed_5hz", "fixed_10hz"])) &
                              (net_cases.service == "local_1s")]
    net_summary = net_cases.groupby(["load", "policy"], as_index=False).agg(
        qualified_recordings=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        mean_transmissions=("transmissions", "mean"))
    net_summary.to_csv(output / "shared_link_25ms_supporting.csv", index=False)
    report = {
        "status": "complete",
        "task_protocol": "causal past-only source, GNSS position correction, asynchronous queries, 100-ms processing, held receiver",
        "timing_primary_candidate": "causal past-only source, asynchronous queries, 100-ms processing, held receiver",
        "network_scope": "separate 25-ms processing simulated shared link; not a matched primary-protocol result",
        "statistical_units": "ten physical recordings for alert/timing; five fixed recording pairs for shared-link contention",
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            task / "task_specification.json", task / "task_per_sequence.csv", task / "alert_events_per_run.csv",
            timing / "timing_per_sequence.csv", network / "per_sequence.csv")},
        "application_summary": application.to_dict("records"),
        "output_sha256": {name: sha256(output / name) for name in (
            "application_per_recording.csv", "application_summary.csv", "application_association.csv",
            "timing_protocol_comparison.csv", "shared_link_25ms_supporting.csv")},
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=TASK)
    parser.add_argument("--timing", type=Path, default=TIMING)
    parser.add_argument("--network", type=Path, default=NETWORK)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_core_synthesis")
    args = parser.parse_args()
    result = summarize(args.task, args.timing, args.network, args.output)
    print(pd.DataFrame(result["application_summary"]).to_string(index=False))
