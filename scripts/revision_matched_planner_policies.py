"""Compare causal policies with saved MILP schedules under the same fixed lag.

Nine outer-specific development recordings select trigger parameters. Every
source pipeline used for that selection excludes the outer test recording.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import delivery_feasibility as planning

ROOT = planning.ROOT
OUT = ROOT / "results/revision_matched_planner_policies_v2"
LOCAL = ("local_1s", "local_5s", "local_10s")
PARAMETERS = {**{f"age_{v:g}": ("age", v) for v in (.2, .3, .5, .8)},
              **{f"error_{v:g}": ("error", v) for v in (.05, .1, .2, .4)}}


def causal_indices(arrays, kind, threshold, lag=1, prefix=300):
    """One causal schedule across seeds, matching the MILP's shared-seed control."""
    if lag != 1:
        raise ValueError("This comparison explicitly uses a one-sample fixed lag")
    n = len(arrays[0]["time_s"])
    x = np.stack([a["estimate_east_m"] for a in arrays])
    y = np.stack([a["estimate_north_m"] for a in arrays])
    theta = np.stack([a["estimate_heading_rad"] for a in arrays])
    delivered = np.arange(n) - lag
    last_sent = prefix - lag
    sent = [last_sent]
    # With lag=1 every packet is acknowledged before the next source tick.
    for i in range(last_sent + 1, n - lag):
        age = (i - last_sent) / 10
        if kind == "fixed":
            send = (i + lag - prefix) % int(round(10 / threshold)) == 0
        elif kind == "age":
            send = age >= threshold - 1e-9
        elif kind == "error":
            movement = np.max((x[:, i] - x[:, last_sent]) ** 2 + (y[:, i] - y[:, last_sent]) ** 2)
            turning = np.max(np.abs(planning.base.wrap(theta[:, i] - theta[:, last_sent])))
            send = movement >= threshold ** 2 or turning >= np.deg2rad(2.) or age >= .5 - 1e-9
        else:
            raise ValueError(kind)
        if send:
            last_sent = i
            sent.append(i)
        delivered[i + lag] = last_sent
    return delivered, len(sent)


def evaluate_group(entries):
    arrays = [replay.load_entry(entry) for entry in sorted(entries, key=lambda e: e["seed"])]
    if len(arrays) != 3:
        raise ValueError("Exactly three model seeds required")
    result = []
    for name, (kind, threshold) in PARAMETERS.items():
        indices, transmissions = causal_indices(arrays, kind, threshold)
        metrics = planning.summarize(arrays, indices)
        requested = [m for m in metrics if m["service"] in LOCAL]
        result.append(dict(policy=name, transmissions=transmissions,
            duration_s=(len(indices) - 300) / 10,
            qualified=int(all(m["qualified"] for m in requested)),
            mean_joint=float(np.mean([m["joint_satisfaction"] for m in requested])),
            **{m["service"] + "_joint": m["joint_satisfaction"] for m in requested}))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = json.loads(replay.DEFAULT_BANK.read_text(encoding="utf-8"))
    rows = []
    groups = {}
    for entry in bank["trajectories"]:
        groups.setdefault((entry["outer"], entry["target"]), []).append(entry)
    cache = OUT / "evaluated_groups"
    cache.mkdir(exist_ok=True)
    code_hash = planning.digest(__file__)
    for (outer, target), entries in sorted(groups.items()):
        path = cache / f"{outer}__{target}.json"
        identities = sorted(e["sha256"] for e in entries)
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["code_sha256"] != code_hash or record["input_sha256"] != identities:
                raise ValueError("Cached policy group has different code or inputs")
            evaluated = record["results"]
        else:
            evaluated = evaluate_group(entries)
            path.write_text(json.dumps(dict(code_sha256=code_hash, input_sha256=identities, results=evaluated), indent=2)
                            + "\n", encoding="utf-8")
        rows.extend(dict(outer=outer, sequence=target, role="test" if outer == target else "development", **r)
                    for r in evaluated)
        print(f"{outer}: {target}", flush=True)
    per = pd.DataFrame(rows)
    per["rate_hz"] = per.transmissions / per.duration_s
    per.to_csv(OUT / "all_development_and_test_policies.csv", index=False)
    selected = []
    for outer, fold in per.groupby("outer"):
        dev = fold[fold.sequence.ne(outer)]
        if dev.sequence.nunique() != 9:
            raise AssertionError("Expected nine outer-specific development recordings")
        scores = dev.groupby("policy", as_index=False).agg(
            development_qualified=("qualified", "sum"), development_rate=("rate_hz", "mean"),
            development_joint=("mean_joint", "mean"))
        for family in ("age", "error"):
            candidates = scores[scores.policy.str.startswith(family + "_")].sort_values(
                ["development_qualified", "development_rate", "development_joint", "policy"],
                ascending=[False, True, False, True])
            choice = candidates.iloc[0]
            test = fold[fold.sequence.eq(outer) & fold.policy.eq(choice.policy)].iloc[0].to_dict()
            selected.append(dict(family=family, **test, development_qualified=int(choice.development_qualified)))
    final = pd.DataFrame(selected)
    # The old saved benchmark contains only 0/200-ms network delays. Solve the
    # 100-ms cases explicitly rather than joining mismatched operating points.
    optimization = []
    for outer in sorted({e["outer"] for e in bank["trajectories"]}):
        entries = groups[outer, outer]
        arrays = [replay.load_entry(e) for e in sorted(entries, key=lambda e: e["seed"])]
        n = len(arrays[0]["time_s"])
        blocks = int(np.ceil((n - 300) / 100))
        periodic = []
        for action, stride in enumerate(planning.STRIDES):
            indices = planning.schedule_indices(n, np.full(blocks, action), 1)
            metrics = planning.summarize(arrays, indices)
            if all(m["qualified"] for m in metrics if m["service"] in LOCAL):
                periodic.append(sum(int(np.ceil(min(100, n - 300 - b * 100) / stride)) for b in range(blocks)))
        edges, counts, costs, denominators = planning.build_factors(arrays, 1)
        actions, info = planning.solve_schedule(edges, counts, costs, denominators, LOCAL, 20.)
        if actions is not None:
            indices = planning.schedule_indices(n, actions, 1)
            replayed = planning.summarize(arrays, indices)
            if not all(m["qualified"] for m in replayed if m["service"] in LOCAL):
                raise AssertionError("Offline witness failed independent replay")
            np.save(OUT / f"offline_actions_{outer}.npy", actions)
        optimization.append(dict(sequence=outer, offline_transmissions=info.get("transmissions", np.nan),
            status="optimal_block_family" if info["solver_status"] == 0 else
                   "infeasible_block_family" if info["solver_status"] == 2 else
                   "feasible_time_limit" if actions is not None else "unresolved",
            solve_seconds=info["solve_seconds"], mip_gap=info["mip_gap"],
            best_periodic_transmissions=min(periodic) if periodic else np.nan))
        print(f"Offline fixed-100ms comparison: {outer}, {optimization[-1]['status']}", flush=True)
    optimizer = pd.DataFrame(optimization)
    optimizer.to_csv(OUT / "offline_100ms_results.csv", index=False)
    final = final.merge(optimizer, on="sequence", validate="many_to_one")
    if len(final) != 20:
        raise AssertionError("Expected two selected online policies for each of ten recordings")
    final["online_minus_offline_transmissions"] = final.transmissions - final.offline_transmissions
    final.to_csv(OUT / "heldout_selected_policies_vs_offline.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", source_manifest_sha256=planning.digest(replay.DEFAULT_BANK),
        code_sha256=code_hash, lag_s=.1, services=LOCAL, parameters=PARAMETERS,
        selection="maximize qualified development recordings, then minimize mean rate; test labels excluded",
        source_exclusion="all nine development trajectories come from the corresponding outer-excluded bank",
        seed_control="one common schedule across the three model seeds; error trigger uses largest source displacement",
        comparison="same source, query clock, fixed latency, receiver and accounting; MILP newly solved at 100ms",
        schedule_classes="online triggers choose arbitrary native-grid updates; MILP optimality is restricted to its block-rate family"),
        indent=2) + "\n", encoding="utf-8")
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
