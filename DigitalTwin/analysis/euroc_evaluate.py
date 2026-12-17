"""Full-pose, causal receiver replay over a complete audited EuRoC source bank."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from DigitalTwin.analysis import euroc_data as data
from DigitalTwin.analysis import euroc_train as train


def receiver_indices(stamps, ready, queries, rate_hz, delay_ms, extra_ms=0):
    stride = 10 // int(rate_hz)
    if rate_hz not in (1, 2, 5, 10):
        raise ValueError("Delivery rate must divide the 10-Hz source")
    source = np.arange(0, len(stamps), stride)
    arrivals = ready[source] + int(round((delay_ms+extra_ms)*1e6))
    order = np.argsort(arrivals, kind="stable")
    arrivals, source = arrivals[order], source[order]
    newest = np.maximum.accumulate(source)
    cursor = np.searchsorted(arrivals, queries, side="right")-1
    valid = cursor >= 0
    index = newest[np.maximum(cursor, 0)]
    age = (queries-stamps[index])/1e9
    return index, valid, age


def held_pose(stamps, ready, poses, sensor_valid, queries, condition, receiver, extra_ms=0):
    index, valid, age = receiver_indices(stamps, ready, queries, condition["rate_hz"], condition["delay_ms"], extra_ms)
    estimate = poses[index].copy()
    valid &= sensor_valid[index]
    if receiver == "constant_velocity":
        prior = np.maximum(index-1, 0)
        dt = np.maximum((stamps[index]-stamps[prior])/1e9, 1e-9)
        velocity = (poses[index, :3, 3]-poses[prior, :3, 3])/dt[:, None]
        relative = np.swapaxes(poses[prior, :3, :3], 1, 2) @ poses[index, :3, :3]
        omega = Rotation.from_matrix(relative).as_rotvec()/dt[:, None]
        estimate[:, :3, 3] += velocity * age[:, None]
        estimate[:, :3, :3] = estimate[:, :3, :3] @ Rotation.from_rotvec(omega*age[:, None]).as_matrix()
        valid &= sensor_valid[prior]
    elif receiver != "hold":
        raise ValueError(receiver)
    return estimate, valid, age


def episodes(queries, observable, passed, stop):
    # Same query-to-next-query weighting as revision_application_timing.failure_metrics.
    weights = np.diff(np.r_[queries, stop])/1e9
    failed = observable & ~passed
    edges = np.diff(np.r_[False, failed, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    durations = np.array([weights[i:j].sum() for i,j in zip(starts, ends)])
    return dict(failure_episodes=len(durations), failure_duration_s=float(durations.sum()),
        max_failure_episode_s=float(durations.max()) if len(durations) else 0.,
        p95_failure_episode_s=float(np.quantile(durations,.95)) if len(durations) else 0.,
        time_weighted_joint=float(weights[observable & passed].sum()/weights[observable].sum()) if observable.any() else np.nan,
        terminal_failure_censored=bool(len(failed) and failed[-1]))


def service_metrics(source, ref, queries, service, condition, receiver, extra_ms, config, shift_ms=0, model="pose"):
    stamps, poses = source["timestamp_ns"], source[model]
    eligible = queries >= stamps[0] + int(round((config["scoring_warmup_s"]+service["horizon_s"])*1e9))
    q = queries[eligible]
    if not len(q):
        raise ValueError("No eligible queries for the service horizon")
    estimate, observable, age = held_pose(stamps, source["availability_ns"], poses, source["sensor_valid"], q, condition, receiver, extra_ms)
    truth, reference_ok = data.interpolate_reference(ref["timestamp_ns"], ref["pose"], ref["valid_intervals"],
                                                    q+int(round(shift_ms*1e6)))
    observable &= reference_ok
    if service["horizon_s"]:
        prior_q = q-int(round(service["horizon_s"]*1e9))
        old, old_valid, old_age = held_pose(stamps, source["availability_ns"], poses, source["sensor_valid"], prior_q, condition, receiver, extra_ms)
        old_truth, old_truth_valid = data.interpolate_reference(ref["timestamp_ns"], ref["pose"], ref["valid_intervals"],
                                                               prior_q+int(round(shift_ms*1e6)))
        observable &= old_valid & old_truth_valid
        age = np.maximum(age, old_age)
        ids = np.flatnonzero(observable)
        estimate[ids] = np.linalg.inv(old[ids]) @ estimate[ids]
        truth[ids] = np.linalg.inv(old_truth[ids]) @ truth[ids]
    ids = np.flatnonzero(observable)
    physical = np.zeros(len(q), bool)
    position, rotation = np.full(len(q), np.nan), np.full(len(q), np.nan)
    if len(ids):
        position[ids] = np.linalg.norm(estimate[ids, :3, 3]-truth[ids, :3, 3], axis=1)
        rotation[ids] = np.rad2deg(Rotation.from_matrix(np.swapaxes(truth[ids, :3, :3],1,2) @ estimate[ids,:3,:3]).magnitude())
        physical[ids] = (position[ids] <= service["position_m"]) & (rotation[ids] <= service["rotation_deg"])
    fresh = age <= service["max_age_s"]+1e-12
    joint = physical & fresh
    omega = float(observable.mean())
    satisfaction = float(joint[observable].mean()) if len(ids) else np.nan
    result = dict(evaluation_samples=len(q), observable_samples=len(ids), observable_fraction=omega,
        physical_satisfaction=float(physical[observable].mean()) if len(ids) else np.nan,
        freshness_satisfaction=float(fresh[observable].mean()) if len(ids) else np.nan,
        joint_satisfaction=satisfaction,
        mean_position_error_m=float(np.mean(position[observable])) if len(ids) else np.nan,
        mean_rotation_error_deg=float(np.mean(rotation[observable])) if len(ids) else np.nan)
    result.update(episodes(q, observable, joint, int(stamps[-1])))
    result["aggregate_outcome"] = ("unobservable" if omega < config["observable_requirement"] else
                                   "qualified" if satisfaction >= config["joint_requirement"] else "unqualified")
    result["burst_outcome"] = ("unobservable" if result["aggregate_outcome"] == "unobservable" else
        "qualified" if result["aggregate_outcome"] == "qualified" and result["max_failure_episode_s"] <= config["maximum_failure_duration_s"] else "unqualified")
    return result


def ledger_category(degraded, ideal):
    if "unobservable" in (degraded, ideal):
        return "unobservable_comparison"
    return {("qualified","qualified"):"already_qualified", ("unqualified","qualified"):"delivery_remediable",
            ("unqualified","unqualified"):"persistent_under_tested_ideal",
            ("qualified","unqualified"):"degraded_only_qualification"}[(degraded,ideal)]


def validate_bank(bank, prepared):
    audit = data.load_json(Path(bank)/"full_audit.json")
    if audit.get("schema") != "euroc_bank_v1" or audit.get("complete") is not True or audit.get("verified_tasks") != 18 or audit.get("expected_tasks") != 18:
        raise ValueError("Evaluation requires a complete audited 18-task bank")
    signature = data.load_json(Path(bank)/"configuration.json")
    if audit.get("signature") != signature or signature["source_sha256"] != data.source_hashes():
        raise ValueError("Bank signature/source mismatch")
    expected = {(t["test"],t["seed"]) for t in train.tasks()}
    if {(r["test"],r["seed"]) for r in audit["rows"]} != expected or len(audit["rows"]) != 18:
        raise ValueError("Missing or duplicate tasks")
    for flight in data.FLIGHTS:
        train.validate_prepared(prepared, flight)
        if data.digest(Path(prepared)/flight/"preparation.json") != signature["prepared_sha256"][flight]:
            raise ValueError("Prepared dataset changed")
    for task in train.tasks():
        row = train.audit_task(Path(bank)/task["task_id"], task, signature, prepared)
        if row not in audit["rows"]:
            raise ValueError("Audit does not match task manifest")
    return signature["config"]


def evaluate(bank, prepared, output):
    config = validate_bank(bank, prepared)
    output = Path(output)
    if output.exists():
        raise ValueError("Use a fresh evaluation output directory")
    output.mkdir(parents=True)
    rows = []
    for task in train.tasks():
        with np.load(Path(bank)/task["task_id"]/"trajectory.npz") as bundle:
            source = {k:bundle[k] for k in bundle.files}
        with np.load(Path(prepared)/task["test"]/"reference.npz") as bundle:
            ref = {k:bundle[k] for k in bundle.files}
        t = source["timestamp_ns"]
        relative = np.arange(0, (int(t[-1])-int(t[0]))/1e9-.1, .1)
        for query_mode in config["query_modes"]:
            q = relative.copy()
            if query_mode == "asynchronous":
                q += np.random.default_rng(config["query_seed"]).uniform(0,.1,len(q))
            queries = int(t[0]) + np.rint(q*1e9).astype(np.int64)
            for model in ("baseline_pose", "pose"):
                for receiver in config["receivers"]:
                    for extra in config["extra_availability_ms"]:
                        for shift in config["reference_shift_ms"]:
                            for condition in config["delivery"]:
                                for service in config["contracts"]:
                                    metrics = service_metrics(source, ref, queries, service, condition, receiver, extra, config, shift, model)
                                    rows.append(dict(flight=task["test"], seed=task["seed"], model=model,
                                        receiver=receiver, extra_availability_ms=extra, reference_shift_ms=shift,
                                        query_mode=query_mode, condition=condition["name"], service=service["name"], **metrics))
    runs = pd.DataFrame(rows)
    runs.to_csv(output/"per_seed_metrics.csv", index=False)
    keys = ["flight", "model", "receiver", "extra_availability_ms", "reference_shift_ms", "query_mode", "condition", "service"]
    numeric = list(runs.select_dtypes(include="number").columns.difference(keys+["seed"]))
    grouped = runs.groupby(keys, as_index=False)[numeric].mean()
    grouped["seeds"] = runs.groupby(keys).size().to_numpy()
    if not grouped.seeds.eq(3).all():
        raise ValueError("Missing seed measurements")
    grouped["aggregate_outcome"] = np.where(grouped.observable_fraction < config["observable_requirement"], "unobservable",
        np.where(grouped.joint_satisfaction >= config["joint_requirement"], "qualified", "unqualified"))
    # Conservatively require every seed to satisfy the burst limit; do not average away a long outage.
    worst = runs.groupby(keys)["max_failure_episode_s"].max().to_numpy()
    grouped["worst_seed_failure_episode_s"] = worst
    grouped["burst_outcome"] = np.where(grouped.aggregate_outcome.eq("unobservable"), "unobservable",
        np.where(grouped.aggregate_outcome.eq("qualified") & (worst <= config["maximum_failure_duration_s"]), "qualified", "unqualified"))
    grouped.to_csv(output/"per_flight_metrics.csv", index=False)
    ledger = []
    for identity, frame in grouped.groupby([k for k in keys if k != "condition"]):
        values = frame.set_index("condition")
        common = dict(zip([k for k in keys if k != "condition"], identity))
        for criterion in ("aggregate_outcome", "burst_outcome"):
            states = {name:values.loc[name, criterion] for name in ("ideal","practical","degraded")}
            ledger.append(dict(**common, criterion=criterion, **states,
                classification=ledger_category(states["degraded"], states["ideal"]),
                practical_restores=states["degraded"]=="unqualified" and states["practical"]=="qualified"))
    ledger_table = pd.DataFrame(ledger)
    ledger_table.to_csv(output/"delivery_ledger.csv", index=False)
    ledger_table[ledger_table.flight != "V1_01_easy"].to_csv(output/"delivery_ledger_without_V1_01.csv", index=False)
    data.save_json(output/"manifest.json", dict(status="complete", source_bank_audit_sha256=data.digest(Path(bank)/"full_audit.json"),
        config=config, independent_unit="physical flight; three seeds aggregated within flight",
        reference="provider Vicon/IMU aligned body pose; reference shift sensitivity -10/0/+10 ms",
        artifacts={p.name:data.digest(p) for p in output.glob("*.csv")}))
    print(f"Complete evaluation: {len(grouped)} repeated-measurement rows across six flights")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=data.ROOT/"results/euroc_loso")
    p.add_argument("--prepared", type=Path, default=data.ROOT/"results/euroc_prepared_aligned")
    p.add_argument("--output", type=Path, default=data.ROOT/"results/euroc_evidence")
    args = p.parse_args()
    evaluate(args.bank, args.prepared, args.output)
