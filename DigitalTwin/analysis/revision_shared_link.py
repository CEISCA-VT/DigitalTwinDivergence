"""Causal update policies on a simulated FIFO bottleneck shared by two twins."""
from __future__ import annotations

import heapq
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as source
from DigitalTwin.analysis import delivery_feasibility as evaluation
from DigitalTwin.analysis import service_timing_budget_study as base

ROOT = base.ROOT
OUT = ROOT / "results/revision_shared_link"
POLICIES = ("fixed_1hz", "fixed_5hz", "fixed_10hz", "age_trigger", "error_trigger")


def wants_packet(a, index, last_received, policy, age_threshold=.3,
                 error_threshold=.1, heading_threshold=2., timeout=.5):
    if policy.startswith("fixed_"):
        rate = int(policy.removeprefix("fixed_").removesuffix("hz"))
        return index % int(10 / rate) == 0
    if last_received < 0:
        return True
    age = a["time_s"][index] - a["time_s"][last_received]
    if policy == "age_trigger":
        return age >= age_threshold - 1e-9
    if policy != "error_trigger":
        raise ValueError(policy)
    # Match the held receiver used in evaluation, rather than assuming prediction.
    x = a["estimate_east_m"][last_received]
    y = a["estimate_north_m"][last_received]
    theta = a["estimate_heading_rad"][last_received]
    position = np.hypot(a["estimate_east_m"][index] - x, a["estimate_north_m"][index] - y)
    angle = abs(np.rad2deg(base.wrap(a["estimate_heading_rad"][index] - theta)))
    return bool(position >= error_threshold or angle >= heading_threshold or age >= timeout - 1e-9)


def simulate(arrays, policy, network_seed, contended=True, config=None):
    """No reference values are read by packet generation, queueing or loss."""
    n = min(len(a["time_s"]) for a in arrays)
    settings = {} if config is None else dict(config)
    end = (n - 1) / 10
    queue = []
    serial = 0

    def push(time, kind, stream=-1, index=-1):
        nonlocal serial
        # Arrivals at a query time are visible to that query and its source tick.
        priority = {"arrival": 0, "background": 1, "tick": 2}[kind]
        heapq.heappush(queue, (time, priority, serial, kind, stream, index))
        serial += 1

    for stream in range(len(arrays)):
        push(settings.get("processing_s", .025), "tick", stream, 0)
    load_mean = settings.get("background_mean", .9 if contended else 0.)
    if load_mean > 0:
        push(0., "background")
    bandwidth = settings.get("bandwidth_bytes_s", 125000.)
    capacity = settings.get("queue_bytes", 32768.)
    finish = 0.
    last = np.full(len(arrays), -1, int)
    sent = np.zeros(len(arrays), int)
    dropped = np.zeros(len(arrays), int)
    trace = [[] for _ in arrays]
    rng = np.random.default_rng(network_seed)
    bad = False
    common_channel = settings.get("common_channel", False)
    if common_channel:
        # Exogenous channel state, losses and jitter are identical across policies.
        channel_rng = np.random.default_rng(network_seed + 91001)
        channel = np.zeros(n + 100, dtype=bool)
        transitions = channel_rng.random(len(channel))
        for j in range(1, len(channel)):
            channel[j] = transitions[j] >= .25 if channel[j - 1] else transitions[j] < .02
        packet_uniform = channel_rng.random((len(arrays), n))
        packet_jitter = channel_rng.uniform(0., .04, (len(arrays), n))
    while queue:
        time, _, _, kind, stream, index = heapq.heappop(queue)
        if time > end:
            break
        if kind == "arrival":
            if index > last[stream]:
                last[stream] = index
                trace[stream].append((time, index))
            continue
        size = 1200 if kind == "background" else 256
        if kind == "tick":
            if index + 1 < n:
                push((index + 1) / 10 + settings.get("processing_s", .025), "tick", stream, index + 1)
            if not wants_packet(arrays[stream], index, last[stream], policy,
                                age_threshold=settings.get("age_threshold", .3),
                                error_threshold=settings.get("error_threshold", .1),
                                heading_threshold=settings.get("heading_threshold", 2.),
                                timeout=settings.get("timeout", .5)):
                continue
            if index >= 300:
                sent[stream] += 1
        else:
            # Bursty cross traffic alternates between 70% and 110% of capacity.
            amplitude = settings.get("background_amplitude", .2)
            load = max(1e-6, load_mean - amplitude if int(time / 4) % 2 == 0 else load_mean + amplitude)
            push(time + size / (bandwidth * load), "background")
        if max(0., finish - time) * bandwidth + size > capacity:
            if kind == "tick" and index >= 300:
                dropped[stream] += 1
            continue
        finish = max(time, finish) + size / bandwidth
        if kind == "tick":
            if common_channel:
                bad = channel[min(len(channel) - 1, int(finish * 10))]
                lost = packet_uniform[stream, index] < (.35 if bad else .01)
                propagation = .02 + packet_jitter[stream, index]
            elif contended:
                bad = rng.random() >= .25 if bad else rng.random() < .02
                lost = rng.random() < (.35 if bad else .01)
                propagation = .02 + rng.uniform(0., .04)
            else:
                lost, propagation = False, .02
            if lost:
                if index >= 300:
                    dropped[stream] += 1
            else:
                push(finish + propagation, "arrival", stream, index)
    outputs = []
    query = np.arange(n) / 10
    for stream, history in enumerate(trace):
        indices = np.full(n, -1, int)
        if history:
            arrivals, stamps = np.asarray(history).T
            available = np.searchsorted(arrivals, query, side="right") - 1
            valid = available >= 0
            indices[valid] = stamps[available[valid]].astype(int)
        if np.any(indices > np.arange(n)) or np.any(np.diff(indices) < 0):
            raise AssertionError("Receiver selected a future or out-of-order source state")
        outputs.append(dict(indices=indices, transmissions=int(sent[stream]),
                            dropped_packets=int(dropped[stream]), received_updates=len(history),
                            arrival_times_s=np.asarray([v[0] for v in history]),
                            arrival_source_indices=np.asarray([v[1] for v in history], dtype=int),
                            scored_duration_s=(n - 300) / 10))
    return outputs


def evaluate_arrivals(a, history, queries, service):
    """Evaluate actual packet arrivals at arbitrary query times, including both local endpoints."""
    times = source.ns(history["arrival_times_s"])
    stamps = history["arrival_source_indices"]

    def select(q):
        pointer = np.searchsorted(times, source.ns(q), side="right") - 1
        if len(stamps) == 0:
            return np.zeros(len(q), int), np.zeros(len(q), bool)
        return stamps[np.maximum(pointer, 0)], pointer >= 0

    horizon = service["horizon_s"]
    q = queries[queries >= base.PREFIX_S + horizon - 1e-8]
    current, observable = select(q)
    reference = source.reference_pose(a, q)
    estimate = np.column_stack([a[k][current] for k in
                                ("estimate_east_m", "estimate_north_m", "estimate_heading_rad")])
    if horizon:
        previous, valid = select(q - horizon)
        old_pose = np.column_stack([a[k][previous] for k in
                                    ("estimate_east_m", "estimate_north_m", "estimate_heading_rad")])
        observable &= valid
        reference = source.relative_pose(source.reference_pose(a, q - horizon), reference)
        estimate = source.relative_pose(old_pose, estimate)
    physical = ((np.linalg.norm(estimate[:, :2] - reference[:, :2], axis=1) <= service["pos_tol_m"])
                & (np.abs(np.rad2deg(base.wrap(estimate[:, 2] - reference[:, 2]))) <= service["heading_tol_deg"]))
    age = (source.ns(q) - source.ns(a["time_s"][current])) / 1e9
    fresh = age <= service["aoi_limit_s"] + 1e-12
    n = int(observable.sum())
    return dict(coverage=float(observable.mean()), physical_satisfaction=float(physical[observable].mean()) if n else np.nan,
                freshness_satisfaction=float(fresh[observable].mean()) if n else np.nan,
                joint_satisfaction=float((physical & fresh)[observable].mean()) if n else np.nan,
                eligible_samples=len(q), observable_samples=n)


def main(out=OUT):
    if (out / "manifest.json").exists():
        raise ValueError("Choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    bank = json.loads(source.DEFAULT_BANK.read_text(encoding="utf-8"))
    lookup = {(e["target"], e["seed"]): e for e in bank["trajectories"] if e["role"] == "outer_test"}
    names = sorted({name for name, _ in lookup})
    rows = []
    for first, second in zip(names[::2], names[1::2]):
        for seed in (42, 1042, 2042):
            entries = [lookup[name, seed] for name in (first, second)]
            arrays = [source.load_entry(entry) for entry in entries]
            for contended in (False, True):
                for policy in POLICIES:
                    outcomes = simulate(arrays, policy, seed, contended)
                    for entry, a, result in zip(entries, arrays, outcomes):
                        for service in base.SERVICES:
                            metrics = evaluation.replay(a, service, result["indices"])
                            rows.append(dict(sequence=entry["target"], pair=first + "+" + second,
                                seed=seed, network="shared_bursty" if contended else "shared_no_background",
                                policy=policy, transmissions=result["transmissions"],
                                dropped_packets=result["dropped_packets"],
                                effective_rate_hz=result["transmissions"] / result["scored_duration_s"],
                                service=service["service"], **metrics))
            print(f"{first} + {second}: seed {seed}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "per_run.csv", index=False)
    keys = ["sequence", "pair", "network", "policy", "service"]
    metrics = list(runs.select_dtypes(include="number").columns.difference(["seed"]))
    sequence = runs.groupby(keys, as_index=False)[metrics].mean()
    sequence["qualified"] = ((sequence.coverage >= .95) & (sequence.joint_satisfaction >= .8)).astype(int)
    sequence.to_csv(out / "per_sequence.csv", index=False)
    sequence.groupby(["network", "policy", "service"], as_index=False).agg(
        qualified_recordings=("qualified", "sum"), mean_joint=("joint_satisfaction", "mean"),
        mean_rate_hz=("effective_rate_hz", "mean"), mean_drops=("dropped_packets", "mean")
    ).to_csv(out / "summary.csv", index=False)
    info = dict(status="complete", source_manifest_sha256=source.hashlib.sha256(source.DEFAULT_BANK.read_bytes()).hexdigest(),
        pairs=list(zip(names[::2], names[1::2])), policies=POLICIES,
        simulation="event-based FIFO link, not a measured wireless testbed",
        bandwidth_bps=1000000, queue_bytes=32768, twin_packet_bytes=256, background_packet_bytes=1200,
        background_load="alternates 70% and 110% every four seconds; both twin streams share same FIFO",
        model_processing_delay_ms=25, propagation_delay_ms="20 + uniform[0,40] under contention; 20 otherwise",
        loss="twin packets: Gilbert-Elliott, good-to-bad .02, bad-to-good .25; loss good .01, bad .35",
        feedback="instantaneous perfect acknowledgement of received state, no reference feedback",
        online_error="source estimate versus held acknowledged receiver state; 0.1m/2deg or 0.5s timeout",
        online_age="send when age of acknowledged receiver state reaches 0.3s",
        fairness="same payload, link, source traces and per-seed network model; no test-label policy tuning",
        statistical_unit="five stream pairs; three source/network seeds averaged; no independent-cell inference",
        comparison_scope="policies within this shared-link model; existing block-MILP uses a different fixed-latency network model")
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.output)
