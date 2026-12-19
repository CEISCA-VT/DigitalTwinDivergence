"""First revision experiments on frozen, past-only outer-test trajectories.

Run from the repository root:
    python -m DigitalTwin.analysis.revision_application_timing

Processing latencies are declared sensitivity settings, not hardware measurements.
Zone monitoring is an exploratory virtual-grid application, not a field trial.
"""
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

from DigitalTwin.analysis import service_timing_budget_study as base

ROOT = base.ROOT
DEFAULT_BANK = ROOT / "results/doubly_nested_causal_loso_slurm/merged_manifest.json"
DEFAULT_OUT = ROOT / "results/revision_application_timing"
CONDITIONS = ((10, 0), (5, 50), (2, 200))
LATENCIES_MS = (0, 25, 100, 200)
QUERY_MODES = ("aligned", "phase25", "phase50", "phase75", "asynchronous", "dense20ms")
ZONE_WIDTHS_M = (2., 5., 10.)


def ns(values):
    return np.rint(np.asarray(values) * 1e9).astype(np.int64)


def query_clock(t, mode):
    # Fixed common observation window avoids scoring different route portions.
    stop = float(t[-1]) - .1
    if mode == "dense20ms":
        return np.arange(base.PREFIX_S, stop, .02)
    phase = {"aligned": 0., "phase25": .025, "phase50": .05, "phase75": .075,
             "asynchronous": 0.}[mode]
    q = np.arange(base.PREFIX_S, stop, .1) + phase
    if mode == "asynchronous":
        q += np.random.default_rng(20261216).uniform(0., .1, len(q))
    return q[q < stop]


def reference_pose(a, q):
    t = a["time_s"]
    return np.column_stack((np.interp(q, t, a["gt_east_m"]),
                            np.interp(q, t, a["gt_north_m"]),
                            np.interp(q, t, np.unwrap(a["gt_heading_rad"])) ))


def receiver_pose(a, q, rate, delay_ms, latency_ms, receiver):
    t = a["time_s"]
    if rate not in base.RATES:
        raise ValueError("Rate must be one of the original study rates")
    source = np.arange(0, len(t), int(round(10 / rate)))
    arrivals = ns(t[source]) + int(round((delay_ms + latency_ms) * 1e6))
    selected = np.searchsorted(arrivals, ns(q), side="right") - 1
    valid = selected >= 0
    index = source[np.maximum(selected, 0)]
    age = (ns(q) - ns(t[index])) / 1e9
    pose = np.column_stack([a[k][index] for k in
                            ("estimate_east_m", "estimate_north_m", "estimate_heading_rad")])
    if receiver == "constant_velocity":
        # The packet carries source-time corrected speed and yaw rate only.
        v, w = a["corrected_v_mps"][index], a["corrected_omega_radps"][index]
        pose[:, 0] += age * v * np.cos(pose[:, 2])
        pose[:, 1] += age * v * np.sin(pose[:, 2])
        pose[:, 2] += age * w
    elif receiver != "hold":
        raise ValueError(receiver)
    pose[~valid] = np.nan
    age[~valid] = np.nan
    return pose, age, valid


def relative_pose(start, end):
    dx, dy = end[:, 0] - start[:, 0], end[:, 1] - start[:, 1]
    c, s = np.cos(start[:, 2]), np.sin(start[:, 2])
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy,
                            base.wrap(end[:, 2] - start[:, 2])))


def failure_metrics(q, fail, observable, stop):
    weights = np.diff(np.r_[q, stop])
    edges = np.diff(np.r_[False, fail & observable, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    durations = np.array([weights[i:j].sum() for i, j in zip(starts, ends)])
    return dict(failure_episodes=len(durations),
                failure_duration_s=float(durations.sum()),
                max_failure_episode_s=float(durations.max()) if len(durations) else 0.,
                p95_failure_episode_s=float(np.quantile(durations, .95)) if len(durations) else 0.,
                failure_time_in_bursts_over_1s=float(durations[durations > 1.].sum()),
                time_weighted_joint=float(np.sum(weights * (observable & ~fail)) /
                                          weights[observable].sum()) if observable.any() else np.nan)


def service_metrics(a, q, pose, age, valid, service, rate, delay, latency, receiver):
    horizon = service["horizon_s"]
    use = q >= base.PREFIX_S + horizon - 1e-8
    current = reference_pose(a, q)
    estimate = pose.copy()
    observable = valid.copy()
    if horizon:
        old, _, old_valid = receiver_pose(a, q - horizon, rate, delay, latency, receiver)
        current = relative_pose(reference_pose(a, q - horizon), current)
        estimate = relative_pose(old, estimate)
        observable &= old_valid
    observable &= np.isfinite(current).all(axis=1) & np.isfinite(estimate).all(axis=1)
    position = np.linalg.norm(estimate[:, :2] - current[:, :2], axis=1)
    heading = np.abs(np.rad2deg(base.wrap(estimate[:, 2] - current[:, 2])))
    physical = (position <= service["pos_tol_m"]) & (heading <= service["heading_tol_deg"])
    fresh = age <= service["aoi_limit_s"] + 1e-12
    joint = physical & fresh
    obs = observable[use]
    n = int(obs.sum())
    coverage = float(obs.mean())
    result = dict(observable_fraction=coverage, evaluation_samples=int(use.sum()), observable_samples=n,
                  physical_satisfaction=float(physical[use][obs].mean()) if n else np.nan,
                  freshness_satisfaction=float(fresh[use][obs].mean()) if n else np.nan,
                  joint_satisfaction=float(joint[use][obs].mean()) if n else np.nan,
                  max_age_s=float(np.max(age[use][obs])) if n else np.nan)
    result.update(failure_metrics(q[use], ~joint[use], obs, float(a["time_s"][-1]) - .1))
    return result


def transition_events(q, zones, valid):
    change = valid[1:] & valid[:-1] & np.any(zones[1:] != zones[:-1], axis=1)
    indices = np.flatnonzero(change) + 1
    return [(tuple(zones[i - 1]), tuple(zones[i]), float(q[i])) for i in indices]


def match_events(truth, predicted, window_s=1.):
    # Match directed transitions once, in chronological order for each transition.
    available = {}
    for before, after, time in predicted:
        available.setdefault((before, after), []).append(time)
    matched, delays, used = 0, [], set()
    for before, after, time in truth:
        candidates = available.get((before, after), [])
        eligible = [(abs(p - time), j, p) for j, p in enumerate(candidates)
                    if ((before, after), j) not in used and abs(p - time) <= window_s + 1e-9]
        if eligible:
            _, j, p = min(eligible)
            used.add(((before, after), j))
            matched += 1
            delays.append(p - time)
    return dict(reference_transitions=len(truth), reported_transitions=len(predicted),
                matched_transitions=matched, missed_transitions=len(truth) - matched,
                unmatched_reported_transitions=len(predicted) - matched,
                mean_signed_transition_delay_s=float(np.mean(delays)) if delays else np.nan,
                p95_absolute_transition_delay_s=float(np.quantile(np.abs(delays), .95)) if delays else np.nan)


def zone_metrics(a, q, pose, age, valid, width):
    ref = reference_pose(a, q)
    # Deployment-known initial pose anchors the grid, without choosing zones to fit errors.
    origin = np.array([a["gt_east_m"][0], a["gt_north_m"][0]]) - width / 2
    truth = np.floor((ref[:, :2] - origin) / width).astype(int)
    predicted = np.floor((np.nan_to_num(pose[:, :2]) - origin) / width).astype(int)
    correct = np.all(truth == predicted, axis=1)
    pos_error = np.linalg.norm(pose[:, :2] - ref[:, :2], axis=1)
    # Position-only task: heading is not needed to identify the occupied zone.
    physical = pos_error <= 1.
    fresh = age <= 1. + 1e-12
    joint = physical & fresh
    fraction = np.mod(pose[:, :2] - origin, width)
    margin = np.min(np.minimum(fraction, width - fraction), axis=1)
    certified = valid & joint & (margin > 1.)
    events = match_events(transition_events(q, truth, np.ones(len(q), bool)),
                          transition_events(q, predicted, valid))
    return dict(zone_width_m=width, observable_fraction=float(valid.mean()),
                application_zone_accuracy=float(correct[valid].mean()) if valid.any() else np.nan,
                task_joint_satisfaction=float(joint[valid].mean()) if valid.any() else np.nan,
                correct_given_joint_pass=float(correct[valid & joint].mean()) if (valid & joint).any() else np.nan,
                correct_given_joint_fail=float(correct[valid & ~joint].mean()) if (valid & ~joint).any() else np.nan,
                boundary_certified_queries=int(certified.sum()),
                boundary_certificate_violations=int((certified & ~correct).sum()), **events)


def load_entry(entry):
    path = ROOT / entry["trajectory"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Input hash mismatch: {path}")
    frame = pd.read_csv(path)
    keys = ("time_s", "gt_east_m", "gt_north_m", "gt_heading_rad", "estimate_east_m",
            "estimate_north_m", "estimate_heading_rad", "corrected_v_mps", "corrected_omega_radps")
    a = {k: frame[k].to_numpy(dtype=float, copy=True) for k in keys}
    a["time_s"] -= a["time_s"][0]
    if not all(np.isfinite(v).all() for v in a.values()) or not np.all(np.diff(a["time_s"]) > 0):
        raise ValueError(f"Invalid signals: {path}")
    return a


def sequence_table(runs, keys, qualification_column):
    metrics = list(runs.select_dtypes(include="number").columns.difference(keys + ["seed"]))
    table = runs.groupby(keys, as_index=False)[metrics].mean()
    table["seeds"] = runs.groupby(keys).size().to_numpy()
    table["qualified"] = ((table.observable_fraction >= .95) &
                           (table[qualification_column] >= .8)).astype(int)
    return table


def summarize(timing, app, out):
    grouping = ["condition", "latency_ms", "query_mode", "receiver", "service"]
    summary = timing.groupby(grouping, as_index=False).agg(
        sequences=("sequence", "nunique"), qualified_cases=("qualified", "sum"),
        mean_joint_satisfaction=("joint_satisfaction", "mean"),
        mean_freshness_satisfaction=("freshness_satisfaction", "mean"),
        median_longest_failure_s=("max_failure_episode_s", "median"))
    summary.to_csv(out / "timing_summary.csv", index=False)
    app_summary = app.groupby(["condition", "latency_ms", "query_mode", "receiver", "zone_width_m"],
                             as_index=False).agg(
        sequences=("sequence", "nunique"), qualified_cases=("qualified", "sum"),
        mean_zone_accuracy=("application_zone_accuracy", "mean"),
        mean_joint_satisfaction=("task_joint_satisfaction", "mean"),
        mean_missed_transitions=("missed_transitions", "mean"),
        mean_reference_transitions=("reference_transitions", "mean"),
        certificate_violations=("boundary_certificate_violations", "sum"))
    app_summary.to_csv(out / "application_summary.csv", index=False)
    selected = summary[(summary.query_mode == "asynchronous") & (summary.service == "local_1s")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    colors = {"ideal": "#0072B2", "practical": "#009E73", "degraded": "#D55E00"}
    for (condition, receiver), group in selected.groupby(["condition", "receiver"]):
        g = group.sort_values("latency_ms")
        axes[0].plot(g.latency_ms, g.mean_joint_satisfaction, marker="o", color=colors[condition],
                     linestyle="-" if receiver == "hold" else "--", label=f"{condition}, {receiver}")
    axes[0].axhline(.8, color="0.4", linestyle=":")
    axes[0].set(xlabel="Additional processing latency (ms)", ylabel="Mean joint satisfaction",
                title="Local 1-s service, asynchronous queries", ylim=(0, 1))
    axes[0].legend(fontsize=6, frameon=False)
    shown = app[(app.zone_width_m == 5.) & (app.query_mode == "asynchronous") & (app.receiver == "hold")]
    for condition, g in shown.groupby("condition"):
        axes[1].scatter(g.task_joint_satisfaction, g.application_zone_accuracy, s=12,
                        alpha=.65, color=colors[condition], label=condition)
    axes[1].set(xlabel="Position-and-age joint satisfaction", ylabel="Correct zone reports / queries",
                title="5-m virtual zones, held receiver state", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "first_experiments.png", dpi=220)
    fig.savefig(out / "first_experiments.pdf")
    plt.close(fig)
    baseline = timing[(timing.latency_ms == 0) & (timing.query_mode == "aligned") & (timing.receiver == "hold")]
    counts = baseline.groupby("condition").qualified.sum().to_dict()
    lines = ["# First revision experiments", "",
             "Past-only outer-test bank. Seeds are averaged within physical recordings.",
             "No models or screening cutoffs are fitted in this experiment.", "",
             f"Aligned, zero-processing-latency qualified counts over 40 cases: {counts}.", "",
             "## Protocol", "",
             "Three delivery points: 10 Hz/0 ms, 5 Hz/50 ms, 2 Hz/200 ms.",
             "Added processing latencies: 0, 25, 100, 200 ms. These are sensitivity values, not measured runtimes.",
             "Queries: aligned 10 Hz; phases 25, 50, 75 ms; seeded asynchronous 10 Hz; dense 20-ms grid.",
             "The dense grid approximates elapsed-time evaluation. It is not an exact continuous-time integral.",
             "Reference poses between samples are interpolated, with heading unwrapped first.",
             "Receiver prediction uses packet-time corrected speed and yaw rate, never future packets or reference data.",
             "Predicted states retain the age of their source measurement.",
             "Failure durations use intervals to the next query, clipped at the common recording endpoint.", "",
             "## Exploratory application", "",
             "Position-based zone monitoring uses square grids with widths 2, 5, and 10 m, anchored at the initial pose.",
             "Widths are declared task variants, not fitted using test errors. No semantic site map is available.",
             "The exploratory position-only contract uses 1-m error, 1-s age, 0.80 satisfaction, 0.95 observability.",
             "These settings are study assumptions, not externally validated application requirements.",
             "Transition matching requires the same directed zone pair within +/-1 s, with one-to-one matching.",
             "Signed delay distinguishes early from late reports. Unmatched reports include early, late and wrong transitions.",
             "A passed 1-m position check certifies zone identity only when the reported pose is over 1 m from every boundary.",
             "The boundary certificate is reference-audited and is not an online error guarantee.",
             "This experiment assesses association with application outcomes. It does not establish field-level task adequacy.", "",
             "See timing_summary.csv and application_summary.csv for condition-level results.",
             "Per-run files preserve seed-specific values; per-sequence files preserve the statistical unit."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(bank, out, max_entries=None):
    if out.exists() and (out / "manifest.json").exists():
        raise ValueError("Choose a fresh output directory to preserve completed results")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(bank.read_text(encoding="utf-8"))
    if manifest.get("feature_derivative_mode") != "causal_backward" or manifest.get("status") != "complete":
        raise ValueError("A complete past-only bank is required")
    entries = [e for e in manifest["trajectories"] if e["role"] == "outer_test"]
    if len(entries) != 30 or len({(e["target"], e["seed"]) for e in entries}) != 30:
        raise ValueError("Expected 30 distinct held-out trajectories")
    if max_entries:
        entries = entries[:max_entries]
    timing_rows, app_rows = [], []
    for number, entry in enumerate(entries, 1):
        a = load_entry(entry)
        for mode in QUERY_MODES:
            q = query_clock(a["time_s"], mode)
            for condition, (rate, delay) in zip(("ideal", "practical", "degraded"), CONDITIONS):
                for latency in LATENCIES_MS:
                    for receiver in ("hold", "constant_velocity"):
                        pose, age, valid = receiver_pose(a, q, rate, delay, latency, receiver)
                        identity = dict(sequence=entry["target"], seed=entry["seed"], condition=condition,
                                        rate_hz=rate, delay_ms=delay, latency_ms=latency,
                                        query_mode=mode, receiver=receiver)
                        for service in base.SERVICES:
                            timing_rows.append(dict(**identity, service=service["service"],
                                **service_metrics(a, q, pose, age, valid, service, rate, delay, latency, receiver)))
                        # Event metrics use the task's 10-Hz query processes, not the dense diagnostic grid.
                        if mode != "dense20ms":
                            for width in ZONE_WIDTHS_M:
                                app_rows.append(dict(**identity, **zone_metrics(a, q, pose, age, valid, width)))
        print(f"[{number}/{len(entries)}] {entry['target']} seed {entry['seed']}", flush=True)
    timing_runs, app_runs = pd.DataFrame(timing_rows), pd.DataFrame(app_rows)
    common = ["sequence", "condition", "rate_hz", "delay_ms", "latency_ms", "query_mode", "receiver"]
    timing = sequence_table(timing_runs, common + ["service"], "joint_satisfaction")
    app = sequence_table(app_runs, common + ["zone_width_m"], "task_joint_satisfaction")
    for name, table in (("timing_per_run", timing_runs), ("timing_per_sequence", timing),
                        ("application_per_run", app_runs), ("application_per_sequence", app)):
        table.to_csv(out / f"{name}.csv", index=False)
    summarize(timing, app, out)
    info = dict(status="smoke_complete" if max_entries else "complete", inputs=entries,
                input_manifest=str(bank), input_manifest_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                conditions=CONDITIONS, latency_ms=LATENCIES_MS, query_modes=QUERY_MODES,
                timing_run_rows=len(timing_runs), application_run_rows=len(app_runs),
                source_availability="causal source timestamp plus declared processing latency plus network delay",
                application_status="exploratory virtual-zone replay; requirements not application-validated",
                independent_unit="physical recording; three seeds averaged within recording")
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-entries", type=int)
    args = parser.parse_args()
    run(args.bank, args.output, args.max_entries)
