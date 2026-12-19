"""Application-contract validation, real-GNSS correction and UGV01 audit.

Run: python -m DigitalTwin.analysis.revision_task_validation
The task specification is written before outcomes are calculated. It is a
declared monitoring use case, not a certified safety requirement.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import service_timing_budget_study as base
from DigitalTwin.analysis import delivery_feasibility as planning

ROOT = base.ROOT
OUT = ROOT / "results/revision_task_validation"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive_contract(speed, margin, deadline, query_gap, actuation, required=.95):
    epsilon = margin - speed * deadline
    age = deadline - query_gap - actuation
    if speed <= 0 or epsilon <= 0 or age <= 0:
        raise ValueError("Inconsistent speed, margin or timing budgets")
    return dict(maximum_speed_mps=speed, spatial_buffer_m=margin,
                alert_deadline_s=deadline, maximum_query_gap_s=query_gap,
                actuation_budget_s=actuation, position_tolerance_m=epsilon,
                maximum_measurement_age_s=age, joint_requirement=required,
                minimum_observable_fraction=.95, maximum_failure_burst_s=deadline,
                distance_budget_m=epsilon + speed * (age + query_gap + actuation))


def load_gnss(sequence, entry, a, device="F9P"):
    if device not in ("F9P", "OEM7"):
        raise ValueError(device)
    path = ROOT / f"public_datasets/im2nav/{sequence}/{sequence}_{device}_GNSS.pos"
    if not path.exists():
        empty = {k: np.array([], dtype=float) for k in ("time", "east", "north", "sigma_e", "sigma_n")}
        return empty, dict(sequence=sequence, source=str(path.relative_to(ROOT)), sha256=None,
                           accepted_quality_rows=0, registration=f"{device} absent; original source retained",
                           independence="not established")
    raw = np.loadtxt(path)
    frame = pd.read_csv(ROOT / entry["trajectory"], usecols=["time_s"])
    start = float(frame.time_s.iloc[0])
    good = np.isfinite(raw[:, :7]).all(axis=1)
    good &= (raw[:, 4] > 0) & (raw[:, 5] > 0)
    good &= np.hypot(raw[:, 4], raw[:, 5]) <= 2.
    raw = raw[good]
    raw = raw[np.argsort(raw[:, 0], kind="stable")]
    if not len(raw):
        empty = {k: np.array([], dtype=float) for k in ("time", "east", "north", "sigma_e", "sigma_n")}
        return empty, dict(sequence=sequence, source=str(path.relative_to(ROOT)), sha256=digest(path),
                           accepted_quality_rows=0, registration="no quality-qualified fixes; original source retained",
                           independence="not established")
    prior = np.flatnonzero(raw[:, 0] <= start)
    anchor = raw[prior[-1]] if len(prior) and start - raw[prior[-1], 0] <= 2. else raw[raw[:, 0] >= start][0]
    anchor_index = max(0, np.searchsorted(a["time_s"], max(0., anchor[0] - start), side="right") - 1)
    # Fixed tangent plane, registered only to the permitted initial pose.
    radius = 6378137.
    east = radius * np.deg2rad(raw[:, 2] - anchor[2]) * np.cos(np.deg2rad(anchor[1]))
    north = radius * np.deg2rad(raw[:, 1] - anchor[1])
    east += a["estimate_east_m"][anchor_index]
    north += a["estimate_north_m"][anchor_index]
    t = raw[:, 0] - start
    keep = (t >= 0) & (t <= a["time_s"][-1])
    result = dict(time=t[keep], east=east[keep], north=north[keep],
                  sigma_e=raw[keep, 5], sigma_n=raw[keep, 4])
    audit = dict(sequence=sequence, source=str(path.relative_to(ROOT)), sha256=digest(path),
                 accepted_quality_rows=int(keep.sum()), initialization_fix_age_s=start - anchor[0],
                 reported_horizontal_sigma_median_m=float(np.median(np.hypot(raw[keep, 4], raw[keep, 5]))),
                 coordinates="local tangent plane; registered to source estimate at first usable fix, or initial pose for an available initial fix",
                 quality_rule="finite positive uncertainty; horizontal reported sigma <= 2 m",
                 independence="distinct measurement file; statistical independence from navigation reference not established")
    return result, audit


def correct_with_gnss(a, gnss, process_variance_per_second=.04, innovation_gate=np.inf):
    """Causal position-offset filter on the saved source, without reference access."""
    result = {k: v.copy() for k, v in a.items()}
    offset, covariance = np.zeros(2), np.full(2, .01)
    pointer, accepted = 0, 0
    native = a["time_s"]
    uncorrected = np.column_stack((a["estimate_east_m"], a["estimate_north_m"]))
    correction_time = 0.
    for i, time in enumerate(native):
        # GNSS observations are applied at their own source times, then the offset
        # is carried forward. The source pose at an off-grid fix is held causally.
        while pointer < len(gnss["time"]) and gnss["time"][pointer] <= time + 1e-9:
            stamp = gnss["time"][pointer]
            covariance += process_variance_per_second * max(0., stamp - correction_time)
            previous = max(0, np.searchsorted(native, stamp, side="right") - 1)
            measured = np.array([gnss["east"][pointer], gnss["north"][pointer]])
            variance = np.maximum(np.array([gnss["sigma_e"][pointer], gnss["sigma_n"][pointer]]), .1) ** 2
            innovation = measured - uncorrected[previous] - offset
            nis = float(np.sum(innovation ** 2 / (covariance + variance)))
            if nis <= innovation_gate:
                gain = covariance / (covariance + variance)
                offset += gain * innovation
                covariance *= 1 - gain
                accepted += 1
            correction_time = stamp
            pointer += 1
        result["estimate_east_m"][i] += offset[0]
        result["estimate_north_m"][i] += offset[1]
    return result, accepted


def task_metrics(a, q, pose, age, valid, contract):
    reference = replay.reference_pose(a, q)
    error = np.linalg.norm(pose[:, :2] - reference[:, :2], axis=1)
    physical = error <= contract["position_tolerance_m"]
    fresh = age <= contract["maximum_measurement_age_s"] + 1e-12
    joint = physical & fresh
    bursts = replay.failure_metrics(q, ~joint, valid, a["time_s"][-1] - .1)
    # Work-area boundaries are fixed map lines, not chosen using test errors.
    shifts = np.array([-15., -5., 5., 15., 25.])
    rows = []
    for axis, origin in enumerate((a["gt_east_m"][0], a["gt_north_m"][0])):
        for shift in shifts:
            boundary = origin + shift
            truth = reference[:, axis] >= boundary
            naive = pose[:, axis] >= boundary
            # Any position compatible with the error and movement budgets may
            # have entered the restricted half-plane. This favors early alerts.
            reach = contract["position_tolerance_m"] + contract["maximum_speed_mps"] * age
            cautious = pose[:, axis] + reach >= boundary
            onsets = np.flatnonzero(~truth[:-1] & truth[1:]) + 1
            for policy, alert in (("direct_position", naive), ("buffered_alert", cautious)):
                missed, delays, certified_misses, censored = 0, [], 0, 0
                for index in onsets:
                    fraction = ((boundary - reference[index - 1, axis]) /
                                (reference[index, axis] - reference[index - 1, axis]))
                    crossing = q[index - 1] + fraction * (q[index] - q[index - 1])
                    deadline = crossing + contract["alert_deadline_s"] - contract["actuation_budget_s"]
                    if deadline > q[-1]:
                        censored += 1
                        continue
                    end = np.searchsorted(q, deadline, side="right")
                    # Already-active alerts have zero detection delay.
                    hits = np.flatnonzero(alert[index:end] & valid[index:end])
                    if len(hits):
                        delays.append(q[index + hits[0]] - crossing)
                    else:
                        missed += 1
                    if valid[index] and joint[index] and not alert[index]:
                        certified_misses += 1
                rows.append(dict(axis=axis, boundary_shift_m=shift, alert_policy=policy,
                    entries=len(onsets) - censored, right_censored_entries=censored, missed_by_deadline=missed,
                    mean_detection_delay_s=float(np.mean(delays)) if delays else np.nan,
                    active_alert_fraction=float(alert[valid].mean()),
                    false_alert_fraction=float((alert[valid] & ~truth[valid]).mean()),
                    missed_at_entry_despite_joint_pass=certified_misses))
    speed = np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1) / np.diff(q)
    common = dict(task_joint_satisfaction=float(joint[valid].mean()),
                  task_physical_satisfaction=float(physical[valid].mean()),
                  task_freshness_satisfaction=float(fresh[valid].mean()),
                  observable_fraction=float(valid.mean()),
                  speed_envelope_exceeded_fraction=float((speed > contract["maximum_speed_mps"]).mean()),
                  **bursts)
    common["qualified"] = int(common["task_joint_satisfaction"] >= contract["joint_requirement"]
                               and common["observable_fraction"] >= contract["minimum_observable_fraction"]
                               and common["max_failure_episode_s"] <= contract["maximum_failure_burst_s"])
    return common, rows


def audit_ugv(out):
    root = ROOT / "public_datasets/UGV01_physical"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    camera_path = ROOT / manifest["matched_camera_calibration"]
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    rows, sensitivity = [], []
    for entry in manifest["current_runs"]:
        folder = root / entry["run_id"]
        path = folder / "aligned_samples.csv"
        frame = pd.read_csv(path)
        summary_path = ROOT / entry["source_fidelity_dir"] / "fidelity_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        t = frame.time_s.to_numpy(float)
        reference = frame[["gt_east_m", "gt_north_m"]].to_numpy(float)
        twin = frame[["twin_east_m", "twin_north_m"]].to_numpy(float)
        sigma = float(entry["sync_uncertainty_s"])
        rows.append(dict(run_id=entry["run_id"], role=entry["role"], sha256=digest(path),
            rows=len(frame), monotone_timestamps=bool(np.all(np.diff(t) > 0)),
            duplicated_times=int(frame.time_s.duplicated().sum()), median_interval_s=float(np.median(np.diff(t))),
            max_interval_s=float(np.max(np.diff(t))), gaps_over_075s=int((np.diff(t) > .75).sum()),
            finite_position_rows=int(np.isfinite(reference).all(axis=1).sum()),
            sync_uncertainty_s=sigma, sync_method=summary["synchronization_method"],
            stationary_reference_jitter_p95_m=summary.get("camera_stationary_jitter_p95_m"),
            camera_reprojection_rms_px=camera["calibration"]["rms_reprojection_error_px"],
            absolute_dynamic_reference_accuracy_m=None,
            calibration_run="calibration" in entry["role"],
            estimator_chosen_after_holdout_comparison="preferred_baseline" in entry["role"],
            fits_original_100ms_query_timing=sigma <= .1,
            audit_conclusion="usable for bounded position sensitivity; insufficient for precise alert timing without synchronization uncertainty analysis"))
        for shift in (-sigma, 0., sigma):
            query = t + shift
            valid = (query >= t[0]) & (query <= t[-1])
            at = np.searchsorted(t, query, side="left").clip(1, len(t) - 1)
            valid &= t[at] - t[at - 1] <= .75
            ref = np.column_stack([np.interp(query, t, reference[:, k]) for k in (0, 1)])
            error = np.linalg.norm(twin[valid] - ref[valid], axis=1)
            sensitivity.append(dict(run_id=entry["run_id"], reference_time_shift_s=shift,
                evaluated_samples=int(valid.sum()), position_rmse_m=float(np.sqrt(np.mean(error ** 2))),
                pass_fraction_010m=float((error <= .1).mean()), pass_fraction_025m=float((error <= .25).mean()),
                pass_fraction_050m=float((error <= .5).mean())))
    pd.DataFrame(rows).to_csv(out / "ugv01_audit.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "ugv01_sync_sensitivity.csv", index=False)
    return rows


def observation_relaxed_upper_bound(maximum_passing_seeds, seeds, gamma):
    """Valid even if seeds have different missing-query masks; may be loose."""
    scores = np.asarray(maximum_passing_seeds)
    n = len(scores)
    required = int(np.ceil(gamma * n - 1e-12))
    if not 0 < gamma <= 1 or n == 0 or seeds < 1:
        raise ValueError("Invalid coverage or population")
    return min(1., float(scores.sum()) / (seeds * required))


def audit_global_bounds(out):
    root = ROOT / "results/delivery_feasibility"
    rows = []
    for bank in ("centered", "causal"):
        for path in sorted((root / "sample_bounds" / bank).glob("*/0ms_global.npz")):
            scores = np.load(path)["maximum_passing_seeds"]
            old = float(scores.mean() / 3)
            relaxed = observation_relaxed_upper_bound(scores, 3, .95)
            rows.append(dict(bank=bank, sequence=path.parent.name, sha256=digest(path),
                full_observation_bound=old, observation_095_bound=relaxed,
                infeasible_full_observation=int(old < .8), infeasible_with_095_observation=int(relaxed < .8),
                scope="global pose; held 10-Hz source; saved fixed latency; original query clock; no prediction",
                age_cap_effect="none on passing global samples: original cap 1.5s exceeds global freshness limit 1s"))
    if not rows:
        raise ValueError("Saved per-query global bounds missing")
    pd.DataFrame(rows).to_csv(out / "global_bound_observation_audit.csv", index=False)
    return rows


def run(out=OUT, device="F9P", innovation_gate=np.inf):
    if (out / "manifest.json").exists():
        raise ValueError("Preserve the completed run; choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    contract = derive_contract(3., 3.5, 1., .1, .1)
    specification = dict(status="locked_before_this_experiment", task="restricted work-area entry alerts",
        contract=contract, map="axis-aligned half-planes at initial position plus -15,-5,5,15,25 metres on each axis",
        requirements_basis="declared engineering use case, not an external safety standard or retrospective best-fit threshold",
        correction=f"{device} GNSS position-offset Kalman filter, q=0.04 m^2/s; sigma floor 0.1m; causal source-pose registration at first usable fix",
        source_comparison="saved past-only source versus same source with causal GNSS position correction",
        innovation_gate=float(innovation_gate) if np.isfinite(innovation_gate) else "none",
        latency_ms=[0, 100], queries=["aligned", "asynchronous"],
        query_gap_note="asynchronous clock is uniform random within successive 100-ms slots and can have gaps approaching 200ms; its contract is rederived using that maximum")
    (out / "task_specification.json").write_text(json.dumps(specification, indent=2) + "\n", encoding="utf-8")
    ugv = audit_ugv(out)
    bound_rows = audit_global_bounds(out)
    bank = json.loads(replay.DEFAULT_BANK.read_text(encoding="utf-8"))
    entries = [e for e in bank["trajectories"] if e["role"] == "outer_test"]
    task_rows, event_rows, source_rows, gnss_rows = [], [], [], []
    for number, entry in enumerate(entries, 1):
        a = replay.load_entry(entry)
        gnss, audit = load_gnss(entry["target"], entry, a, device)
        corrected, updates = correct_with_gnss(a, gnss, innovation_gate=innovation_gate)
        gnss_rows.append(dict(**audit, seed=entry["seed"], updates_applied=updates))
        for estimator, signals in (("original", a), ("gnss_corrected", corrected)):
            position = np.hypot(signals["estimate_east_m"] - signals["gt_east_m"],
                                signals["estimate_north_m"] - signals["gt_north_m"])
            source_rows.append(dict(sequence=entry["target"], seed=entry["seed"], estimator=estimator,
                position_rmse_m=float(np.sqrt(np.mean(position ** 2))), p95_position_error_m=float(np.quantile(position, .95))))
            for mode in ("aligned", "asynchronous"):
                q = replay.query_clock(signals["time_s"], mode)
                # The random-slot clock has a provable 0.2-s maximum gap.
                task_contract = derive_contract(3., 3.5, 1., .2 if mode == "asynchronous" else .1, .1)
                for condition, (rate, delay) in zip(("ideal", "practical", "degraded"), replay.CONDITIONS):
                    for latency in (0, 100):
                        for receiver in ("hold", "constant_velocity"):
                            pose, age, valid = replay.receiver_pose(signals, q, rate, delay, latency, receiver)
                            identity = dict(sequence=entry["target"], seed=entry["seed"], estimator=estimator,
                                query_mode=mode, condition=condition, latency_ms=latency, receiver=receiver,
                                derived_age_limit_s=task_contract["maximum_measurement_age_s"])
                            common, events = task_metrics(signals, q, pose, age, valid, task_contract)
                            task_rows.append(dict(**identity, **common))
                            event_rows.extend(dict(**identity, **event) for event in events)
        print(f"[{number}/{len(entries)}] corrected source and alert task: {entry['target']} seed {entry['seed']}", flush=True)
    runs, events, sources = pd.DataFrame(task_rows), pd.DataFrame(event_rows), pd.DataFrame(source_rows)
    for name, table in (("task_per_run", runs), ("alert_events_per_run", events),
                        ("source_per_run", sources), ("gnss_input_audit", pd.DataFrame(gnss_rows))):
        table.to_csv(out / f"{name}.csv", index=False)
    keys = ["sequence", "estimator", "query_mode", "condition", "latency_ms", "receiver", "derived_age_limit_s"]
    numeric = list(runs.select_dtypes(include="number").columns.difference(keys + ["seed", "qualified"]))
    seq = runs.groupby(keys, as_index=False)[numeric].mean()
    # Averages do not conceal a seed-specific sustained outage.
    seq["worst_seed_failure_burst_s"] = runs.groupby(keys).max_failure_episode_s.max().to_numpy()
    seq["qualified"] = ((seq.task_joint_satisfaction >= .95) & (seq.observable_fraction >= .95)
                         & (seq.worst_seed_failure_burst_s <= 1.)).astype(int)
    seq.to_csv(out / "task_per_sequence.csv", index=False)
    seq.groupby(keys[1:], as_index=False).agg(qualified_recordings=("qualified", "sum"),
        mean_joint=("task_joint_satisfaction", "mean"),
        median_worst_seed_failure_s=("worst_seed_failure_burst_s", "median")).to_csv(out / "task_summary.csv", index=False)
    sources.groupby(["sequence", "estimator"], as_index=False).mean(numeric_only=True).drop(columns="seed").to_csv(
        out / "source_per_sequence.csv", index=False)
    buffered = events[events.alert_policy.eq("buffered_alert")]
    if buffered.missed_at_entry_despite_joint_pass.sum() != 0:
        raise AssertionError("Buffered alert violated its geometric pointwise certificate")
    info = dict(status="complete", task_specification_sha256=digest(out / "task_specification.json"),
        source_code_sha256=digest(__file__), input_manifest_sha256=digest(replay.DEFAULT_BANK),
        trajectories=entries, gnss_device=device, task_rows=len(runs), event_rows=len(events), ugv_audits=len(ugv),
        global_bound_rows=len(bound_rows), buffered_alert_certificate_violations=0,
        gnss_reference_independence="not established; actual measurement file, not reference-derived synthetic anchors",
        manuscript_modified=False)
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--gnss-device", choices=("F9P", "OEM7"), default="F9P")
    parser.add_argument("--innovation-gate", type=float, default=np.inf)
    args = parser.parse_args()
    run(args.output, args.gnss_device, args.innovation_gate)
