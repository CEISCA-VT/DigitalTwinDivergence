"""UGV01 ledger sensitivity to measured synchronization and assumed position error.

Position bounds are sensitivity assumptions, not measured reference accuracy.
The shift envelope is sampled, not a proof over every continuous clock offset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_task_validation as audit
from DigitalTwin.analysis.ugv01_position_remediability_ledger import interval_has_large_gap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_ugv01_robustness"


def bracket_valid(t, q, gap):
    hi = np.searchsorted(t, q, side="left").clip(1, len(t) - 1)
    exact = np.isclose(t[hi], q, atol=1e-10, rtol=0)
    return (q >= t[0]) & (q <= t[-1]) & ((t[hi] - t[hi - 1] <= gap) | exact)


def evaluate(frame, service, rate, delay, shift, epsilon, sigma, gamma=.8):
    t = frame.time_s.to_numpy(float)
    xy = frame[["twin_east_m", "twin_north_m"]].to_numpy(float)
    gt = frame[["gt_east_m", "gt_north_m"]].to_numpy(float)
    horizon = float(service["horizon_s"])
    # A common eligible interval for every tested offset and exact-time horizons.
    q = t[(t >= t[0] + sigma + horizon) & (t <= t[-1] - sigma)]
    stride = max(1, int(round(1. / rate / np.median(np.diff(t)))))
    source = np.arange(0, len(t), stride)
    arrivals = t[source] + delay

    def state(query):
        index = np.searchsorted(arrivals, query + 1e-12, side="right") - 1
        return source[index.clip(0)], index >= 0

    now, valid = state(q)
    reference = np.column_stack([np.interp(q + shift, t, gt[:, k]) for k in (0, 1)])
    estimate = xy[now].copy()
    valid &= bracket_valid(t, q + shift, .75)
    if horizon:
        old, previous_valid = state(q - horizon)
        estimate -= xy[old]
        reference -= np.column_stack([np.interp(q - horizon + shift, t, gt[:, k]) for k in (0, 1)])
        valid &= previous_valid & bracket_valid(t, q - horizon + shift, .75)
        lo = np.searchsorted(t, q - horizon + shift, side="right") - 1
        hi = np.searchsorted(t, q + shift, side="left").clip(0, len(t) - 1)
        valid &= ~interval_has_large_gap(t, lo.clip(0), hi, .75)
    error = np.linalg.norm(estimate - reference, axis=1)
    freshness = q - t[now] <= float(service["aoi_limit_s"]) + 1e-12
    allowance = epsilon * (2 if horizon else 1)
    tolerance = float(service["position_tolerance_m"])
    denominator = int(valid.sum())
    if denominator == 0:
        return dict(observable=0., lower_joint=np.nan, nominal_joint=np.nan, upper_joint=np.nan,
                    lower_qualified=False, upper_qualified=False)
    lower = float(((error + allowance <= tolerance) & freshness)[valid].mean())
    nominal = float(((error <= tolerance) & freshness)[valid].mean())
    upper = float(((np.maximum(0., error - allowance) <= tolerance) & freshness)[valid].mean())
    observable = float(valid.mean())
    return dict(observable=observable, lower_joint=lower, nominal_joint=nominal, upper_joint=upper,
                lower_qualified=observable >= gamma and lower >= .8,
                upper_qualified=observable >= gamma and upper >= .8)


def category(degraded, ideal):
    if degraded and ideal:
        return "already_qualified"
    if ideal:
        return "delivery_remediable"
    if degraded:
        return "degradation_induced"
    return "persistent"


def main():
    if (OUT / "manifest.json").exists():
        raise ValueError("Preserve completed robustness study")
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "docs/protocols/ugv01_position_ledger_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    manifest_path = ROOT / "public_datasets/UGV01_physical/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = []
    for run in manifest["current_runs"]:
        frame = pd.read_csv(ROOT / "public_datasets/UGV01_physical" / run["run_id"] / "aligned_samples.csv")
        sigma = float(run["sync_uncertainty_s"])
        for shift in np.linspace(-sigma, sigma, 41):
            for epsilon in (0., .02, .05, .10):
                for service in protocol["services"]:
                    for condition, rate, delay in (("degraded", 1, .2), ("ideal", 2, 0.)):
                        rows.append(dict(run_id=run["run_id"], calibration_run="calibration" in run["role"],
                            service=service["service"], condition=condition, shift_s=float(shift),
                            assumed_reference_error_m=epsilon,
                            **evaluate(frame, service, rate, delay, shift, epsilon, sigma)))
        print(run["run_id"], flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "all_shift_results.csv", index=False)
    records = []
    for key, group in data.groupby(["run_id", "calibration_run", "service", "assumed_reference_error_m"]):
        d, i = (group[group.condition == name] for name in ("degraded", "ideal"))
        d_options = {False, True} if d.lower_qualified.all() != d.upper_qualified.any() else {bool(d.lower_qualified.all())}
        i_options = {False, True} if i.lower_qualified.all() != i.upper_qualified.any() else {bool(i.lower_qualified.all())}
        possibilities = sorted({category(dv, iv) for dv in d_options for iv in i_options})
        records.append(dict(zip(["run_id", "calibration_run", "service", "assumed_reference_error_m"], key),
            degraded_joint_min=float(d.lower_joint.min()), degraded_joint_max=float(d.upper_joint.max()),
            ideal_joint_min=float(i.lower_joint.min()), ideal_joint_max=float(i.upper_joint.max()),
            minimum_observable=float(group.observable.min()), possible_categories="|".join(possibilities),
            stable_category=len(possibilities) == 1))
    pd.DataFrame(records).to_csv(OUT / "ledger_robustness.csv", index=False)
    inputs = [protocol_path, manifest_path] + [ROOT / "public_datasets/UGV01_physical" / r["run_id"] / "aligned_samples.csv"
                                              for r in manifest["current_runs"]]
    result = dict(status="complete", shift_samples=41, original_gamma=.8, original_eta=.8,
        position_error_assumptions_m=[0, .02, .05, .1], timing="exact service horizons; common scored interval across shifts",
        interpretation="sampled clock sensitivity and conditional spatial-error bounds, not measured reference accuracy",
        possible_categories="conservative Cartesian product of outcome envelopes, not all jointly attainable",
        code_sha256=audit.digest(__file__), input_sha256={str(p.relative_to(ROOT)): audit.digest(p) for p in inputs})
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
