"""Compare task pass fractions with observed work-area alert decisions."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def prepare(source: Path, policy: str) -> pd.DataFrame:
    task = pd.read_csv(source / "task_per_sequence.csv")
    events = pd.read_csv(source / "alert_events_per_run.csv")
    scope = {"estimator": "gnss_corrected", "query_mode": "asynchronous",
             "latency_ms": 100, "receiver": "hold"}
    for column, value in scope.items():
        task = task[task[column].eq(value)]
        events = events[events[column].eq(value)]
    events = events[events.alert_policy.eq(policy)]
    keys = ["sequence", "condition"]
    grouped = events.groupby(keys, as_index=False).agg(
        entries=("entries", "sum"), missed=("missed_by_deadline", "sum"),
        mean_false_alert_fraction=("false_alert_fraction", "mean"),
        censored=("right_censored_entries", "sum"))
    grouped["missed_fraction"] = grouped.missed / grouped.entries
    result = task.merge(grouped, on=keys, validate="one_to_one")
    if result.sequence.nunique() != 10 or len(result) != 30 or result.entries.le(0).any():
        raise ValueError("Expected three delivery conditions on ten recordings")
    if result.censored.ne(0).any():
        raise ValueError("Censored entries need a separate event denominator")
    return result


def sweep(rows: pd.DataFrame, maximum_missed: float) -> pd.DataFrame:
    good = rows.missed_fraction.le(maximum_missed) & rows.mean_false_alert_fraction.le(0.05)
    output = []
    for scope, frame in [("all", rows), ("ideal", rows[rows.condition.eq("ideal")])]:
        for threshold in THRESHOLDS:
            accepted = frame.task_joint_satisfaction.ge(threshold) & frame.observable_fraction.ge(0.95)
            actual = good.loc[frame.index]
            output.append({"scope": scope, "joint_threshold": threshold,
                           "alert_miss_limit": maximum_missed,
                           "accepted": int(accepted.sum()),
                           "accepted_meeting_alert_target": int((accepted & actual).sum()),
                           "accepted_missing_alert_target": int((accepted & ~actual).sum()),
                           "rejected_meeting_alert_target": int((~accepted & actual).sum()),
                           "recordings": frame.sequence.nunique(), "cells": len(frame)})
    return pd.DataFrame(output)


def crossfit(rows: pd.DataFrame, maximum_missed: float) -> pd.DataFrame:
    good = rows.missed_fraction.le(maximum_missed) & rows.mean_false_alert_fraction.le(0.05)
    output = []
    for held in sorted(rows.sequence.unique()):
        dev = rows.sequence.ne(held)
        candidates = [threshold for threshold in THRESHOLDS
                      if not ((rows.task_joint_satisfaction.ge(threshold) & ~good) & dev).any()]
        threshold = min(candidates) if candidates else float("inf")
        test = rows.sequence.eq(held)
        accepted = test & rows.task_joint_satisfaction.ge(threshold) & rows.observable_fraction.ge(0.95)
        output.append({"held_recording": held, "selected_threshold": threshold,
                       "development_recordings": int(rows.loc[dev, "sequence"].nunique()),
                       "accepted": int(accepted.sum()),
                       "accepted_missing_alert_target": int((accepted & ~good).sum()),
                       "accepted_meeting_alert_target": int((accepted & good).sum())})
    return pd.DataFrame(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/revision_task_validation_final")
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_alert_thresholds")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for policy in ("direct_position", "buffered_alert"):
        rows = prepare(args.source, policy)
        rows.to_csv(args.output / f"{policy}_per_recording.csv", index=False)
        pd.concat([sweep(rows, limit) for limit in (0.00, 0.05, 0.10)], ignore_index=True).to_csv(
            args.output / f"{policy}_sweep.csv", index=False)
        crossfit(rows, 0.05).to_csv(args.output / f"{policy}_heldout.csv", index=False)
    print(args.output)


if __name__ == "__main__":
    main()
