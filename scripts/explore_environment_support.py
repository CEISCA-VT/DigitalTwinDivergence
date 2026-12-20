"""Exploratory prefix abstention on the saved state (not alert) holdouts."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


FEATURES = ["speed_mean", "speed_p95", "yaw_abs_mean", "yaw_abs_p95",
            "accel_abs_p95", "turn_fraction"]


def support(train, query):
    # Calibrate novelty against the nearest *other environment* in development.
    group = train.index.str.replace(r"\d+$", "", regex=True).to_numpy()
    scale = train.std(ddof=0).replace(0, 1)
    x = (train / scale).to_numpy()
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    distances[group[:, None] == group[None, :]] = np.inf
    calibration = distances.min(axis=1)
    nearest = np.linalg.norm(x - (query / scale).to_numpy(), axis=1).min()
    rules = {"original": True, "within_ranges": bool(
        ((query >= train.min()) & (query <= train.max())).all())}
    for q in (100, 75, 50):
        rules[f"nearest_p{q}"] = nearest <= np.percentile(calibration, q)
    return nearest, rules


def run():
    root = Path("results/environment_holdout_evidence")
    if json.loads((root / "manifest.json").read_text())["status"] != "complete":
        raise ValueError("Incomplete evidence")
    runs = pd.read_csv(root / "per_run.csv")
    method = "service_empirical"
    predictions = pd.read_csv(root / "predictions.csv").query(
        "method == @method and role == 'test'")
    counts = pd.read_csv(root / "heldout_counts.csv").query("method == @method")
    rows = []
    for env, fold in predictions.groupby("outer_environment"):
        features = runs.loc[runs.outer_environment == env, ["sequence", *FEATURES]]
        features = features.drop_duplicates().set_index("sequence")
        assert features.index.is_unique and len(features) == 10
        dev = features.drop(fold.sequence.unique())
        assert not dev.index.str.replace(r"\d+$", "", regex=True).isin([env]).any()
        for seq, block in fold.groupby("sequence"):
            assert len(block) == 80
            assert all(set(s.split(";")) == set(dev.index) for s in block.training_sequences)
            distance, rules = support(dev, features.loc[seq])
            targets = counts[(counts.environment == env) & (counts.sequence == seq)]
            for target, group in targets.groupby("target_acceptance"):
                assert group.cutoff.nunique() == 1
                accepted = block.score >= group.cutoff.iloc[0]
                false = accepted & (block.actual_qualified == 0)
                assert (accepted.sum(), false.sum()) == (group.accepted.sum(), group.false_qualified.sum())
                for rule, keep in rules.items():
                    if target != .25 and rule != "original":
                        continue
                    rows.append(dict(environment=env, sequence=seq, target=target,
                                     rule=rule, distance=distance, supported=keep,
                                     accepted=int(accepted.sum()) * keep,
                                     false=int(false.sum()) * keep))
    data = pd.DataFrame(rows)
    data["correct"] = data.accepted - data.false
    summary = data.groupby(["target", "rule"])[["accepted", "false", "correct"]].sum()
    assert tuple(summary.loc[(.25, "original")]) == (149, 37, 112)
    out = Path("results/exploratory_environment_support")
    out.mkdir(exist_ok=True)
    data.to_csv(out / "per_recording.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(summary)
    print(data[data.target == .25].pivot(index="sequence", columns="rule", values="accepted").to_string())


if __name__ == "__main__":
    run()
