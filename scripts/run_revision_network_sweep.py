"""Network load and trigger-parameter sweep with exogenous common traces."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as source
from DigitalTwin.analysis import revision_shared_link as network
from DigitalTwin.analysis import delivery_feasibility as evaluation
from DigitalTwin.analysis import service_timing_budget_study as base

ROOT = base.ROOT
LOADS = (0., .3, .6, .85, 1.05)
POLICIES = {"fixed_1hz": ("fixed_1hz", {}), "fixed_5hz": ("fixed_5hz", {}),
            "fixed_10hz": ("fixed_10hz", {}),
            **{f"age_{v:g}s": ("age_trigger", {"age_threshold": v}) for v in (.2, .3, .5)},
            **{f"error_{v:g}m": ("error_trigger", {"error_threshold": v}) for v in (.05, .1, .2)}}


def run(out):
    if (out / "manifest.json").exists():
        raise ValueError("Choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(source.DEFAULT_BANK.read_text(encoding="utf-8"))
    lookup = {(e["target"], e["seed"]): e for e in inputs["trajectories"] if e["role"] == "outer_test"}
    names = sorted({s for s, _ in lookup})
    pairs = list(zip(names[::2], names[1::2]))
    protocol = dict(loads=LOADS, policies=POLICIES, bandwidth_bps=1000000, packet_bytes=256,
        queue_bytes=32768, background_packet_bytes=1200, processing_delay_s=.025,
        background_amplitude=.2, channel="time-indexed 100-ms Gilbert-Elliott states, pGB=.02, pBG=.25",
        loss="good .01, bad .35; common random numbers by stream and source index",
        propagation="20 ms + common uniform[0,40] ms", feedback="instantaneous acknowledgements",
        parameter_selection="fixed before the sweep; all variants reported; no best-on-test policy selected",
        query_modes=["aligned", "asynchronous"],
        task_direction="advisor agreement reported by user; numeric contract unchanged from preceding experiment",
        statistical_unit="five fixed stream pairs; three model/network seeds averaged within pair",
        source_manifest_sha256=hashlib.sha256(source.DEFAULT_BANK.read_bytes()).hexdigest(),
        code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (Path(__file__), Path(network.__file__), Path(evaluation.__file__))})
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    rows = []
    for first, second in pairs:
        for seed in (42, 1042, 2042):
            entries = [lookup[name, seed] for name in (first, second)]
            arrays = [source.load_entry(e) for e in entries]
            for load in LOADS:
                for label, (policy, parameters) in POLICIES.items():
                    settings = dict(background_mean=load, common_channel=True, **parameters)
                    outcomes = network.simulate(arrays, policy, seed, config=settings)
                    for entry, a, result in zip(entries, arrays, outcomes):
                        n = len(result["indices"])
                        signals = {k: v[:n] for k, v in a.items()}
                        for mode in ("aligned", "asynchronous"):
                            q = source.query_clock(signals["time_s"], mode)
                            for service in base.SERVICES:
                                metrics = network.evaluate_arrivals(signals, result, q, service)
                                rows.append(dict(sequence=entry["target"], pair=first + "+" + second, seed=seed,
                                    load=load, policy=label, service=service["service"], query_mode=mode,
                                    transmissions=result["transmissions"], dropped=result["dropped_packets"],
                                    rate_hz=result["transmissions"] / result["scored_duration_s"], **metrics))
            pd.DataFrame(rows).to_csv(out / "per_run_partial.csv", index=False)
            print(f"{first} + {second}, seed {seed}: all {len(LOADS)} loads and {len(POLICIES)} policies", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_run.csv", index=False)
    keys = ["sequence", "pair", "load", "policy", "service", "query_mode"]
    metrics = list(per.select_dtypes(include="number").columns.difference(["seed", "load"]))
    seq = per.groupby(keys, as_index=False)[metrics].mean()
    if not per.groupby(keys).size().eq(3).all():
        raise AssertionError("Three seeds required for every cell")
    seq["qualified"] = ((seq.coverage >= .95) & (seq.joint_satisfaction >= .8)).astype(int)
    seq.to_csv(out / "per_sequence.csv", index=False)
    summary = seq.groupby(["load", "policy", "service", "query_mode"], as_index=False).agg(
        qualified=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        mean_rate_hz=("rate_hz", "mean"), mean_drops=("dropped", "mean"))
    summary.to_csv(out / "summary.csv", index=False)
    # Pair-level bootstrap retains contention dependencies and repeated seeds.
    pair = seq.groupby(["pair", "load", "policy", "service", "query_mode"], as_index=False).joint_satisfaction.mean()
    intervals = []
    ii = np.random.default_rng(20261216).integers(0, 5, (5000, 5))
    for (load, policy, service, mode), g in pair.groupby(["load", "policy", "service", "query_mode"]):
        if len(g) != 5:
            raise AssertionError("Expected all five workload pairs")
        values = g.sort_values("pair").joint_satisfaction.to_numpy()
        lo, hi = np.quantile(values[ii].mean(axis=1), [.025, .975])
        intervals.append(dict(load=load, policy=policy, service=service, query_mode=mode,
                              mean_joint=values.mean(), ci_low=lo, ci_high=hi))
    pd.DataFrame(intervals).to_csv(out / "pair_bootstrap.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for policy in ("fixed_5hz", "fixed_10hz", "age_0.3s", "error_0.1m"):
        d = summary[summary.service.eq("local_1s") & summary.policy.eq(policy)
                    & summary.query_mode.eq("asynchronous")].sort_values("load")
        label = policy.replace("_", " ")
        axes[0].plot(d.load * 100, d.qualified, marker="o", label=label)
        axes[1].plot(d.load * 100, d.mean_rate_hz, marker="o", label=label)
    axes[0].set(xlabel="Mean background load (% of link capacity)", ylabel="Qualified recordings out of 10", ylim=(-.3, 10.3))
    axes[1].set(xlabel="Mean background load (% of link capacity)", ylabel="Mean transmissions per second", ylim=(0, 10.5))
    axes[0].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "network_load_sweep.png", dpi=220)
    fig.savefig(out / "network_load_sweep.pdf")
    plt.close(fig)
    (out / "manifest.json").write_text(json.dumps(dict(status="complete", rows=len(per),
        sequence_cells=len(seq), protocol_sha256=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
        manuscript_changed=False), indent=2) + "\n", encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_network_load_sweep_async")
    args = parser.parse_args()
    run(args.output)
