"""Fixed-rate shared-link test matched to the asynchronous 100-ms replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import revision_shared_link as link
from DigitalTwin.analysis import service_timing_budget_study as base


ROOT = base.ROOT
LOADS = (0., .6, .85)
POLICIES = ("fixed_5hz", "fixed_10hz")


def run(output: Path, max_pairs: int | None = None) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    bank_path = replay.DEFAULT_BANK
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    lookup = {(row["target"], row["seed"]): row for row in bank["trajectories"] if row["role"] == "outer_test"}
    names = sorted({name for name, _ in lookup})
    pairs = list(zip(names[::2], names[1::2]))
    if len(pairs) != 5 or len(lookup) != 30:
        raise ValueError("Expected all ten physical recordings and three seeds")
    selected = pairs if max_pairs is None else pairs[:max_pairs]
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(status="running", loads=LOADS, policies=POLICIES, pairs=selected,
        complete_design=max_pairs is None, processing_delay_s=.1, query_mode="asynchronous",
        receiver="hold", independent_unit="physical recording pair", seeds=(42, 1042, 2042),
        network="simulated two-stream FIFO link with common Gilbert-Elliott loss and jitter",
        bank_sha256=hashlib.sha256(bank_path.read_bytes()).hexdigest())
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    rows = []
    for first, second in selected:
        for seed in protocol["seeds"]:
            entries = [lookup[name, seed] for name in (first, second)]
            arrays = [replay.load_entry(entry) for entry in entries]
            for load in LOADS:
                for policy in POLICIES:
                    histories = link.simulate(arrays, policy, seed, config=dict(
                        processing_s=.1, background_mean=load, background_amplitude=.2,
                        common_channel=True))
                    for entry, a, history in zip(entries, arrays, histories):
                        q = replay.query_clock(a["time_s"][:len(history["indices"])], "asynchronous")
                        for service in base.SERVICES:
                            metrics = link.evaluate_arrivals(a, history, q, service)
                            rows.append(dict(sequence=entry["target"], pair=first + "+" + second,
                                seed=seed, load=load, policy=policy, service=service["service"],
                                transmissions=history["transmissions"], dropped=history["dropped_packets"], **metrics))
        pd.DataFrame(rows).to_csv(output / "per_run_partial.csv", index=False)
        print(f"Completed pair {first}+{second}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(output / "per_run.csv", index=False)
    keys = ["sequence", "pair", "load", "policy", "service"]
    metrics = ["coverage", "physical_satisfaction", "freshness_satisfaction", "joint_satisfaction",
               "transmissions", "dropped", "eligible_samples", "observable_samples"]
    if runs.groupby(keys).size().ne(3).any():
        raise AssertionError("Every cell must have exactly three seed runs")
    seq = runs.groupby(keys, as_index=False)[metrics].mean()
    seq["qualified"] = ((seq.coverage >= .95) & (seq.joint_satisfaction >= .8)).astype(int)
    seq.to_csv(output / "per_sequence.csv", index=False)
    summary = seq.groupby(["load", "policy", "service"], as_index=False).agg(
        qualified_recordings=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        mean_transmissions=("transmissions", "mean"))
    summary.to_csv(output / "summary.csv", index=False)
    pair = seq.groupby(["pair", "load", "policy", "service"], as_index=False).joint_satisfaction.mean()
    intervals = []
    random = np.random.default_rng(20261217)
    indices = random.integers(0, len(selected), size=(5000, len(selected)))
    for (load, policy, service), group in pair.groupby(["load", "policy", "service"]):
        values = group.sort_values("pair").joint_satisfaction.to_numpy()
        if len(values) != len(selected):
            raise AssertionError("A recording pair is missing")
        low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
        intervals.append(dict(load=load, policy=policy, service=service,
            mean_joint=float(values.mean()), pair_bootstrap_low=float(low), pair_bootstrap_high=float(high)))
    pd.DataFrame(intervals).to_csv(output / "pair_bootstrap.csv", index=False)
    contrasts = []
    for (load, service), group in pair.groupby(["load", "service"]):
        wide = group.pivot(index="pair", columns="policy", values="joint_satisfaction").sort_index()
        difference = (wide.fixed_5hz-wide.fixed_10hz).to_numpy()
        low, high = np.quantile(difference[indices].mean(axis=1), [.025, .975])
        contrasts.append(dict(load=load, service=service, mean_5hz_minus_10hz=float(difference.mean()),
                              pair_bootstrap_low=float(low), pair_bootstrap_high=float(high)))
    pd.DataFrame(contrasts).to_csv(output / "paired_policy_differences.csv", index=False)
    protocol["status"] = "complete" if max_pairs is None else "smoke_only"
    protocol["rows"] = len(runs)
    protocol["output_sha256"] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                                for name in ("per_run.csv", "per_sequence.csv", "summary.csv",
                                             "pair_bootstrap.csv", "paired_policy_differences.csv")}
    (output / "manifest.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(summary.loc[summary.service == "local_1s"].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_matched_network_100ms")
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    run(args.output, args.max_pairs)
