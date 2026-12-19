"""Freshness-limited global bounds with arbitrary missing-query masks and query phases."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import revision_task_validation as task
from DigitalTwin.analysis import service_timing_budget_study as base

ROOT = base.ROOT
OUT = ROOT / "results/revision_global_feasibility"


def bound(arrays, queries, latency_ms, position_limit, heading_limit_deg, age_limit, gamma):
    t = arrays[0]["time_s"]
    clock = replay.ns(t)
    query = replay.ns(queries)
    latest = np.searchsorted(clock + int(round(latency_ms * 1e6)), query, side="right") - 1
    # Only current-state freshness limits candidates; there is no extra age cap.
    span = int(np.ceil(age_limit * 10)) + 2
    candidates = latest[:, None] - np.arange(span)[None, :]
    valid = candidates >= 0
    safe = np.maximum(candidates, 0)
    valid &= query[:, None] - clock[safe] <= int(round(age_limit * 1e9))
    score = np.zeros(candidates.shape, dtype=np.uint8)
    for a in arrays:
        reference = replay.reference_pose(a, queries)
        position = np.hypot(a["estimate_east_m"][safe] - reference[:, 0, None],
                            a["estimate_north_m"][safe] - reference[:, 1, None])
        angle = np.abs(np.rad2deg(base.wrap(a["estimate_heading_rad"][safe] - reference[:, 2, None])))
        score += valid & (position <= position_limit) & (angle <= heading_limit_deg)
    best = score.max(axis=1)
    return float(best.mean() / len(arrays)), task.observation_relaxed_upper_bound(best, len(arrays), gamma)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = json.loads(replay.DEFAULT_BANK.read_text(encoding="utf-8"))
    by_sequence = {}
    for e in bank["trajectories"]:
        if e["role"] == "outer_test":
            by_sequence.setdefault(e["target"], []).append(e)
    rows = []
    for sequence, entries in by_sequence.items():
        arrays = [replay.load_entry(e) for e in entries]
        for mode in ("aligned", "asynchronous"):
            q = replay.query_clock(arrays[0]["time_s"], mode)
            for processing in (0, 25, 100):
                for network in (0, 50, 200):
                    for name, pos, heading, age, eta in (
                        ("original_global_pose", 1., 5., 1., .8),
                        ("work_area_position", .5, np.inf, .7 if mode == "asynchronous" else .8, .95)):
                        full, relaxed = bound(arrays, q, processing + network, pos, heading, age, .95)
                        rows.append(dict(sequence=sequence, query_mode=mode, processing_ms=processing,
                            network_ms=network, service=name, full_observation_upper_bound=full,
                            observation_095_upper_bound=relaxed, required_satisfaction=eta,
                            certified_infeasible=int(relaxed + 1e-12 < eta)))
        print(sequence, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "per_sequence.csv", index=False)
    frame.groupby(["query_mode", "processing_ms", "network_ms", "service"], as_index=False).agg(
        certified_infeasible=("certified_infeasible", "sum"),
        mean_bound=("observation_095_upper_bound", "mean")).to_csv(OUT / "summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", input_sha256=task.digest(replay.DEFAULT_BANK),
        code_sha256=task.digest(__file__), source="past-only outer-test bank",
        bound="min(1, sum of pointwise maximum passing-seed counts / (seeds*ceil(gamma*N)))",
        scope="common causal source selection across seeds; held states; specified query clock and availability delay",
        missing_evidence="each seed may discard arbitrary queries up to 5%; this enlarges actual observability choices",
        relaxed_constraints="independent source selection per query; no consistency required; no auxiliary global age cap",
        exclusions="not a bound for receiver prediction or new source models; local previous-endpoint bounds unchanged",
        work_area="upper bound addresses position-and-age satisfaction; additional burst requirement can only reduce feasibility"),
        indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
