"""Replay the locked work-area task as on-time, late and absent alert decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import revision_task_validation as task


ROOT = replay.ROOT
SHIFTS = (-15., -5., 5., 15., 25.)
CONDITIONS = dict(zip(("ideal", "practical", "degraded"), replay.CONDITIONS))


def classify_entries(q, truth, alert, valid, boundary, reference_axis, deadline_s):
    """Return one event per observed outside-to-inside transition."""
    onsets = np.flatnonzero(~truth[:-1] & truth[1:]) + 1
    records = []
    for start in onsets:
        fraction = (boundary-reference_axis[start-1]) / (reference_axis[start]-reference_axis[start-1])
        crossing = q[start-1] + fraction*(q[start]-q[start-1])
        deadline = crossing + deadline_s
        if deadline > q[-1]:
            records.append(dict(outcome="right_censored", first_alert_delay_s=np.nan,
                                unalerted_zone_s=np.nan))
            continue
        exit_candidates = np.flatnonzero(~truth[start:])
        exit_index = start + int(exit_candidates[0]) if len(exit_candidates) else len(q)
        # A warning already active just before entry is a timely warning.
        preactive = bool(valid[start-1] and alert[start-1])
        hits = np.flatnonzero(alert[start:exit_index] & valid[start:exit_index])
        hit = start + int(hits[0]) if len(hits) else None
        if preactive:
            outcome, delay, uncovered = "on_time", 0., 0.
        elif hit is None:
            outcome, delay = "absent", np.nan
            uncovered = float(q[exit_index] - crossing if exit_index < len(q) else q[-1]-crossing)
        else:
            delay = float(q[hit]-crossing)
            outcome = "on_time" if q[hit] <= deadline + 1e-12 else "late"
            uncovered = delay
        records.append(dict(outcome=outcome, first_alert_delay_s=delay,
                            unalerted_zone_s=max(0., uncovered)))
    return records


def run(output: Path):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    prior = ROOT / "results/revision_task_validation_final"
    spec_path = prior / "task_specification.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec["status"] != "locked_before_this_experiment" or spec["correction"].split()[0] != "OEM7":
        raise ValueError("Expected the frozen OEM7 work-area contract")
    bank = json.loads(replay.DEFAULT_BANK.read_text(encoding="utf-8"))
    entries = [row for row in bank["trajectories"] if row["role"] == "outer_test"]
    if len(entries) != 30:
        raise ValueError("Expected ten recordings and three model seeds")
    output.mkdir(parents=True)
    rows = []
    for entry in entries:
        a = replay.load_entry(entry)
        gnss, _ = task.load_gnss(entry["target"], entry, a, "OEM7")
        a, _ = task.correct_with_gnss(a, gnss, innovation_gate=spec["innovation_gate"])
        q = replay.query_clock(a["time_s"], "asynchronous")
        reference = replay.reference_pose(a, q)
        for condition, (rate, delay) in CONDITIONS.items():
            pose, age, valid = replay.receiver_pose(a, q, rate, delay, 100, "hold")
            for axis in (0, 1):
                for shift in SHIFTS:
                    boundary = float(a[("gt_east_m", "gt_north_m")[axis]][0] + shift)
                    truth = reference[:, axis] >= boundary
                    direct = pose[:, axis] >= boundary
                    cautious = pose[:, axis] + (spec["contract"]["position_tolerance_m"] +
                        spec["contract"]["maximum_speed_mps"]*age) >= boundary
                    for policy, alert in (("direct_position", direct), ("buffered_alert", cautious)):
                        decisions = classify_entries(q, truth, alert, valid, boundary, reference[:, axis],
                            spec["contract"]["alert_deadline_s"]-spec["contract"]["actuation_budget_s"])
                        early = valid & alert & (reference[:, axis] < boundary-spec["contract"]["spatial_buffer_m"])
                        for decision in decisions:
                            rows.append(dict(sequence=entry["target"], seed=entry["seed"],
                                condition=condition, axis=axis, boundary_shift_m=shift,
                                policy=policy, early_alert_query_fraction=float(early[valid].mean()), **decision))
        print(f"Processed {entry['target']} seed {entry['seed']}", flush=True)
    events = pd.DataFrame(rows)
    events.to_csv(output / "per_entry.csv", index=False)
    counts = events.groupby(["sequence", "condition", "policy", "outcome"]).size().unstack(fill_value=0)
    for category in ("on_time", "late", "absent", "right_censored"):
        if category not in counts:
            counts[category] = 0
    counts = counts.reset_index()
    longest = events.groupby(["sequence", "condition", "policy"], as_index=False).unalerted_zone_s.max()
    counts = counts.merge(longest, on=["sequence", "condition", "policy"], validate="one_to_one")
    counts.rename(columns={"unalerted_zone_s": "longest_unalerted_zone_s"}, inplace=True)
    previous = pd.read_csv(prior / "alert_events_per_run.csv")
    previous = previous.loc[(previous.estimator == "gnss_corrected") &
        (previous.query_mode == "asynchronous") & (previous.latency_ms == 100) &
        (previous.receiver == "hold")]
    previous = previous.groupby(["sequence", "condition", "alert_policy"], as_index=False).agg(
        prior_entries=("entries", "sum"), prior_misses=("missed_by_deadline", "sum"))
    checked = counts.merge(previous, left_on=["sequence", "condition", "policy"],
        right_on=["sequence", "condition", "alert_policy"], validate="one_to_one")
    if len(checked) != 60 or ((checked.on_time+checked.late+checked.absent) != checked.prior_entries).any() or \
            ((checked.late+checked.absent) != checked.prior_misses).any():
        raise AssertionError("Event decisions do not reconcile with the locked task run")
    counts.to_csv(output / "per_recording.csv", index=False)
    summary = counts.groupby(["condition", "policy"], as_index=False)[
        ["on_time", "late", "absent", "right_censored"]].sum()
    summary.to_csv(output / "summary.csv", index=False)
    manifest = dict(status="complete", task_specification_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        source_manifest_sha256=hashlib.sha256(replay.DEFAULT_BANK.read_bytes()).hexdigest(),
        protocol="OEM7 corrected causal source, asynchronous queries, 100-ms processing, held receiver; locked boundaries and contract",
        statistical_unit="physical recording; boundary events and three seeds are repeated observations",
        event_count=len(events), output_sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest()
            for name in ("per_entry.csv", "per_recording.csv", "summary.csv")})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_alert_decisions")
    args = parser.parse_args()
    run(args.output)
