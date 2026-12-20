"""Freeze from local evidence or replay screening from tracked compact inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import explore_environment_support as motion
from scripts import explore_source_support as source


SNAP = Path("evidence/revision_support_snapshot")
ROOT = Path("results/environment_holdout_evidence")
KEY = ["outer_environment", "sequence", "service", "rate_hz", "delay_ms"]
ENV = ["building", "parking", "playground", "street"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(path):
    return pd.read_csv(path, float_precision="round_trip")


def audit(folder, write=False):
    labels = table(folder / "labels.csv")
    features = table(folder / "prefix.csv").set_index("sequence")
    check(len(features) == 10 and features.index.is_unique, "recordings")
    check(len(labels) == 3200 and not labels.duplicated(KEY).any()
          and labels.qualified.isin([0, 1]).all(), "cell grid")
    decisions = table(folder / "per_recording.csv")
    controls = table(folder / "motion.csv")
    results, sensitivity = [], []
    for env in ENV:
        fold = labels[labels.outer_environment == env]
        matrix = fold.pivot(index="sequence", columns=KEY[2:], values="qualified")
        check(matrix.shape == (10, 80) and not matrix.isna().any().any(), "incomplete fold")
        test = matrix.index[matrix.index.str.startswith(env)]
        dev = matrix.drop(test)
        # Recompute inner leave-one-recording-out scores and the tie-preserving cutoff.
        inner = ((dev.sum() - dev) / (len(dev) - 1)).to_numpy().ravel()
        scores = dev.mean()
        candidates = np.r_[np.inf, np.unique(inner)]
        def accepted(target):
            cutoff = min(candidates, key=lambda t: (abs((inner >= t).mean() - target), -t))
            return scores >= cutoff
        base = accepted(.25)
        train = features.loc[dev.index]
        for seq in test:
            row = features.loc[seq]
            truth = matrix.loc[seq].astype(bool)
            for series in (truth, base):
                delays = series.unstack()
                check(delays[[25, 50, 100]].nunique(axis=1).eq(1).all(), "delay mismatch")
            unique = ~base.index.get_level_values("delay_ms").isin([25, 50])
            gates = {"original": True, "available": pd.notna(row.OEM7)}
            for col in ("OEM7", "F9P", "disagreement"):
                values = train[col].dropna()
                if pd.notna(row[col]):
                    for removed in values.index:
                        limit = values.drop(removed).max()
                        sensitivity.append([seq, col, removed, limit, row[col] > limit])
                for q in (50, 75, 100):
                    for mode in ("retain", "abstain"):
                        gates[f"{col}_{q}_{mode}"] = (mode == "retain" if pd.isna(row[col])
                            else row[col] <= np.percentile(values, q))
            for rule, keep in gates.items():
                chosen = base & keep
                results.append([env, seq, rule, chosen.sum(), (chosen & ~truth).sum(),
                                (chosen & truth).sum(), (chosen & unique).sum(),
                                (chosen & ~truth & unique).sum()])
            _, flags = motion.support(train[motion.FEATURES], row[motion.FEATURES])
            for rec in controls[controls.sequence == seq].itertuples():
                chosen = accepted(rec.target) & flags[rec.rule]
                check((chosen.sum(), (chosen & ~truth).sum(), (chosen & truth).sum()) ==
                      (rec.accepted, rec.false, rec.correct), "motion control mismatch")
    check(len(controls) == 130 and not controls.duplicated(["target","rule","sequence"]).any(),
          "missing motion controls")
    keys = ["environment", "sequence", "rule"]
    counts = ["accepted", "false", "correct"]
    rebuilt = pd.DataFrame(results, columns=keys + counts + ["distinct_accepted", "distinct_false"])
    pd.testing.assert_frame_equal(rebuilt.set_index(keys)[counts].sort_index(),
                                  decisions.set_index(keys)[counts].sort_index())
    summary = rebuilt.groupby("rule").sum(numeric_only=True)
    summary["risk"] = summary.false / summary.accepted
    summary["building_false"] = rebuilt[rebuilt.environment == "building"].groupby("rule").false.sum()
    sensitivity = pd.DataFrame(sensitivity, columns=["sequence","signal","removed","limit","excluded"])
    for name, frame in [("summary", summary.reset_index()), ("leave_one_out", sensitivity)]:
        path = folder / (name + ".csv")
        if write:
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(frame, table(path))
    return summary


def freeze(folder):
    check(__debug__, "run with assertions enabled")
    check(not folder.exists(), "use a new output directory")
    source.run()
    motion.run()
    raw = pd.read_csv(ROOT / "per_run.csv")
    groups = raw.groupby(KEY)
    check(groups.size().eq(3).all() and groups.seed.nunique().eq(3).all(), "seed coverage")
    metrics = ["coverage", "physical_satisfaction", "freshness_satisfaction", "joint_satisfaction"]
    means = groups[metrics].mean()
    qualified = means.ge([.95, .8, .8, .8]).all(axis=1).astype(int).rename("qualified")
    pred = pd.read_csv(ROOT / "predictions.csv").query("method == 'service_empirical'")
    pd.testing.assert_series_equal(qualified, pred.set_index(KEY).actual_qualified.sort_index(),
                                   check_names=False)
    prefix = table(Path("results/exploratory_source_support/prefix.csv")).set_index("sequence")
    features = raw[["sequence", *motion.FEATURES]].drop_duplicates().set_index("sequence")
    check(features.index.is_unique, "motion features differ across folds")
    folder.mkdir(parents=True)
    prefix.join(features).to_csv(folder / "prefix.csv")
    qualified.to_csv(folder / "labels.csv")
    for name, src in [("motion", "environment"), ("per_recording", "source")]:
        path = Path(f"results/exploratory_{src}_support/per_recording.csv")
        (folder / (name + ".csv")).write_bytes(path.read_bytes())
    audit(folder, True)
    inputs = [ROOT / n for n in ("predictions.csv","heldout_counts.csv","per_run.csv","manifest.json")]
    clock = Path("results/revision_task_validation_final/manifest.json")
    inputs.append(clock)
    inputs.append(Path("evidence/revision_task_snapshot/task_screening_prefix_diagnosis_final/prefix_features.csv"))
    for entry in json.loads(clock.read_text())["trajectories"]:
        if entry["role"] == "outer_test" and entry["seed"] == 42:
            path = Path(entry["trajectory"])
            check(digest(path) == entry["sha256"], "clock source hash")
            inputs.append(path)
    for seq in prefix.index:
        inputs.extend(sorted(Path("public_datasets/im2nav", seq).glob("*_GNSS.pos")))
    manifest = dict(study="exploratory_state_support", status="complete",
                    inputs={p.as_posix():digest(p) for p in inputs},
                    files={p.name:digest(p) for p in sorted(folder.glob("*.csv"))})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify(folder=SNAP):
    manifest = json.loads((folder / "manifest.json").read_text())
    check(manifest["status"] == "complete" and set(manifest["files"]) ==
          {"prefix.csv","labels.csv","motion.csv","per_recording.csv","summary.csv","leave_one_out.csv"},
          "invalid manifest")
    for name, expected in manifest["files"].items():
        check(digest(folder / name) == expected, f"hash mismatch: {name}")
    return audit(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify tracked snapshot (default)")
    mode.add_argument("--output", type=Path, help="rebuild into a new directory instead of verify-only")
    args = parser.parse_args()
    if args.output:
        freeze(args.output)
    print(verify(args.output or SNAP).loc[["original", "OEM7_100_retain", "OEM7_100_abstain"]].to_string())
