"""Development-selected risk/acceptance curves and nearby-coverage comparisons."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_screening_comparisons"
SOURCES = {
    "past_only": ROOT / "results/structured_qualification_baselines/causal/predictions.csv",
    "buffered_centered": ROOT / "results/buffered_centered_heldout_100ms/buffered_100ms/predictions.csv",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    targets = np.round(np.arange(.02, .901, .01), 2)
    for bank, path in SOURCES.items():
        pred = pd.read_csv(path)
        for (outer, method), fold in pred.groupby(["outer_sequence", "method"]):
            inner = fold[fold.prediction_role.ne("outer_test")]
            test = fold[fold.prediction_role.eq("outer_test")]
            if len(inner) != 720 or len(test) != 80:
                raise ValueError("Expected nine development grids and one test grid")
            for item in fold.itertuples():
                if {outer, item.sequence} & set(item.training_sequences.split(";")):
                    raise AssertionError("Stored prediction has fitting leakage")
            candidates = np.r_[np.inf, np.unique(inner.score)[::-1], -np.inf]
            acceptance = (inner.score.to_numpy()[:, None] >= candidates).mean(axis=0)
            for target in targets:
                # Candidates are descending, so argmin retains the higher cutoff at ties.
                errors = np.abs(acceptance - target)
                best = np.flatnonzero(np.isclose(errors, errors.min(), rtol=0, atol=1e-12))[0]
                cutoff = candidates[best]
                accepted = test.score.ge(cutoff)
                for service in ["all"] + sorted(test.service.unique()):
                    use = np.ones(len(test), bool) if service == "all" else test.service.eq(service)
                    rows.append(dict(bank=bank, sequence=outer, method=method, target=target,
                        service=service, cutoff=cutoff, training_acceptance=acceptance[best],
                        accepted=int((accepted & use).sum()),
                        false=int((accepted & use & test.actual_qualified.eq(0)).sum()), cells=int(np.sum(use))))
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_sequence.csv", index=False)
    totals = per.groupby(["bank", "method", "target", "service"], as_index=False)[["accepted", "false", "cells"]].sum()
    totals["acceptance"] = totals.accepted / totals.cells
    totals["risk"] = totals.false / totals.accepted.replace(0, np.nan)
    totals.to_csv(OUT / "risk_acceptance.csv", index=False)
    pairs = []
    for bank in SOURCES:
        pooled = totals[(totals.bank == bank) & totals.service.eq("all")]
        reference = pooled[pooled.method.eq("service_empirical")]
        for target in (.25, .5):
            point = reference[np.isclose(reference.target, target)].iloc[0]
            for method, choices in pooled.groupby("method"):
                if method == "service_empirical":
                    continue
                choice = choices.assign(distance=(choices.acceptance - point.acceptance).abs()).sort_values(
                    ["distance", "target"]).iloc[0]
                pair = per[(per.bank == bank) & per.service.eq("all")]
                first = pair[pair.method.eq("service_empirical") & np.isclose(pair.target, target)].sort_values("sequence")
                second = pair[pair.method.eq(method) & np.isclose(pair.target, choice.target)].sort_values("sequence")
                np.testing.assert_array_equal(first.sequence, second.sequence)
                ii = np.random.default_rng(20261216).integers(0, 10, (5000, 10))
                risk = []
                for frame in (first, second):
                    n = frame.accepted.to_numpy()[ii].sum(axis=1)
                    f = frame.false.to_numpy()[ii].sum(axis=1)
                    risk.append(np.divide(f, n, out=np.full(5000, np.nan), where=n > 0))
                delta = risk[0] - risk[1]
                delta = delta[np.isfinite(delta)]
                low, high = np.quantile(delta, [.025, .975]) if len(delta) else (np.nan, np.nan)
                pairs.append(dict(bank=bank, method=method, reference_target=target,
                    comparator_target=float(choice.target), surface_acceptance=float(point.acceptance),
                    comparator_acceptance=float(choice.acceptance), acceptance_gap=float(choice.distance),
                    within_2_percentage_points=bool(choice.distance <= .02 + 1e-12),
                    risk_difference_surface_minus_comparator=float(point.risk - choice.risk), ci_low=low, ci_high=high))
    pd.DataFrame(pairs).to_csv(OUT / "paired_nearby_acceptance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, bank in zip(axes, SOURCES):
        pooled = totals[(totals.bank == bank) & totals.service.eq("all")]
        for method, g in pooled.groupby("method"):
            g = g[g.accepted > 0].drop_duplicates(["accepted", "false"]).sort_values("acceptance")
            ax.plot(g.acceptance * 100, g.risk * 100, marker=".", markersize=3,
                    linewidth=1.2, label=method.replace("service_specific_", "").replace("_", " "))
        ax.set(title=bank.replace("_", " "), xlabel="Held-out settings accepted (%)", xlim=(0, 90), ylim=(0, 100))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("False qualifications among accepted (%)")
    axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "risk_acceptance.png", dpi=220)
    fig.savefig(OUT / "risk_acceptance.pdf")
    plt.close(fig)
    solve = pd.read_csv(ROOT / "results/delivery_feasibility/optimization_results.csv")
    solve.groupby(["bank", "service_group"], as_index=False).agg(
        cases=("sequence", "size"), timed_solves=("solve_seconds", "count"),
        median_solve_seconds=("solve_seconds", "median"), max_solve_seconds=("solve_seconds", "max")
    ).to_csv(OUT / "existing_solver_runtimes.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", sources={k: str(v) for k, v in SOURCES.items()},
        input_sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in SOURCES.items()},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        targets=targets.tolist(), selection="each cutoff chosen only from inner development scores; ties preserved",
        paired_comparison="nearest attained acceptance, selected by coverage distance only; gaps explicitly reported",
        environment_holdout="not performed: existing upstream models exclude at most two recordings, not a full three-recording environment",
        uncertainty="5000 paired resamples of ten complete physical recordings"), indent=2) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
