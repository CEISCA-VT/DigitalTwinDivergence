"""Exploratory GNSS prefix gates on the environment-held-out state surface."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prefix(seq, start):
    sensors = {}
    row = {"sequence": seq}
    for name in ("OEM7", "F9P"):
        path = Path("public_datasets/im2nav") / seq / f"{seq}_{name}_GNSS.pos"
        if not path.exists():
            continue
        raw = np.loadtxt(path)
        raw = raw[(raw[:, 0] >= start) & (raw[:, 0] <= start + 29.9 + 1e-8)]
        raw = raw[np.isfinite(raw[:, :6]).all(axis=1)]
        if not len(raw):
            continue
        assert (np.diff(raw[:, 0]) > 0).all()
        sensors[name] = raw
        row[name] = np.median(np.hypot(raw[:, 4], raw[:, 5]))
    if len(sensors) == 2:
        a, b = sensors.values()
        times, i, j = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
        row["paired_epochs"] = len(times)
        if len(times) >= 2:
            # Compare displacement, not absolute antenna positions.
            scale = 111320 * np.array([1., np.cos(np.deg2rad(a[i[0], 1]))])
            diff = (a[i, 1:3] - b[j, 1:3]) * scale
            row["disagreement"] = np.median(np.linalg.norm(np.diff(diff, axis=0), axis=1))
    return row


def run():
    root = Path("results/environment_holdout_evidence")
    assert json.loads((root / "manifest.json").read_text())["status"] == "complete"
    entries = json.loads(Path("results/revision_task_validation_final/manifest.json").read_text())
    # Only read the common recording clock, never predictions from ordinary LOSO.
    features = pd.DataFrame([prefix(e["target"], pd.read_csv(
        e["trajectory"], usecols=["time_s"], nrows=1).iloc[0, 0])
        for e in entries["trajectories"] if e["role"] == "outer_test" and e["seed"] == 42
    ]).set_index("sequence")
    assert features.index.is_unique and len(features) == 10
    saved = pd.read_csv("evidence/revision_task_snapshot/task_screening_prefix_diagnosis_final/prefix_features.csv")
    expected = saved.groupby("sequence").gnss_sigma.first().reindex(features.index)
    np.testing.assert_allclose(features.OEM7.fillna(10), expected)
    pred = pd.read_csv(root / "predictions.csv").query(
        "method == 'service_empirical' and role == 'test'")
    counts = pd.read_csv(root / "heldout_counts.csv").query(
        "method == 'service_empirical' and target_acceptance == 0.25")
    rows = []
    for env, fold in pred.groupby("outer_environment"):
        dev = features.drop(fold.sequence.unique())
        assert not dev.index.str.startswith(env).any()
        for seq, block in fold.groupby("sequence"):
            assert len(block) == 80 and all(set(x.split(";")) == set(dev.index)
                                           for x in block.training_sequences)
            group = counts[counts.sequence == seq]
            assert group.cutoff.nunique() == 1
            accept = block.score >= group.cutoff.iloc[0]
            gates = {"original": True, "available": pd.notna(features.at[seq, "OEM7"])}
            for signal in ("OEM7", "F9P", "disagreement"):
                value = features.at[seq, signal]
                for pct in (100, 75, 50):
                    limit = dev[signal].quantile(pct / 100)
                    for missing in ("retain", "abstain"):
                        gates[f"{signal}_{pct}_{missing}"] = (
                            missing == "retain" if pd.isna(value) else value <= limit)
            for rule, keep in gates.items():
                selected = accept & bool(keep)
                false = (selected & block.actual_qualified.eq(0)).sum()
                if rule == "original":
                    assert (selected.sum(), false) == (group.accepted.sum(), group.false_qualified.sum())
                rows.append(dict(environment=env, sequence=seq, rule=rule,
                                 accepted=selected.sum(), false=false, correct=selected.sum()-false))
    data = pd.DataFrame(rows)
    summary = data.groupby("rule")[["accepted", "false", "correct"]].sum()
    assert tuple(summary.loc["original"]) == (149, 37, 112)
    summary["risk"] = summary.false / summary.accepted
    summary["building_false"] = data.query("environment == 'building'").groupby("rule").false.sum()
    out = Path("results/exploratory_source_support")
    out.mkdir(exist_ok=True)
    features.to_csv(out / "prefix.csv")
    data.to_csv(out / "per_recording.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(features)
    print(summary.to_string())


if __name__ == "__main__":
    run()
