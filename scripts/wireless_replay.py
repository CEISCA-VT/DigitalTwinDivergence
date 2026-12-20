"""Audit a physical testbed tarball and replay measured arrivals on frozen i2Nav states."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


N = 9500
STEP = 200_000_000
CONDITIONS = {"B": "baseline", "C": "continuous", "U": "bursty"}
FILES = ("transmissions.csv", "receptions.csv", "packet_trace.csv",
         "background_traffic.csv", "system_metrics.csv", "device_events.csv", "audit.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def flag(values):
    result = values.astype(str).str.lower().map({"true":True, "false":False, "1":True, "0":False})
    require(result.notna().all(), f"Invalid boolean: {values.name}")
    return result.astype(bool)


def scored(df):
    return df[df.measurement_phase.str.lower().isin(["scored", "measurement", "measure"])].copy()


def seconds_match(values, ns, label):
    actual = pd.to_numeric(values, errors="raise").to_numpy(float)
    require(np.allclose(actual, ns / 1e9, atol=1.1e-9, rtol=0, equal_nan=True), label)


def audit_trial(files, synthetic=False):
    meta = json.loads(files["manifest.json"])
    trial = meta["trial_id"]
    require(meta["status"] == "complete" and meta["synthetic"] is synthetic, "Capture type/status")
    require(json.loads(files["audit.json"])["status"].lower() in ("pass", "complete"), "Trial audit")
    for name in FILES:
        require(hashlib.sha256(files[name]).hexdigest() == meta["sha256"][name], f"Hash: {name}")
    def csv(name):
        return pd.read_csv(io.BytesIO(files[name + ".csv"]), float_precision="round_trip",
                           dtype={"actual_release_ns":"Int64","arrival_ns":"Int64"})
    tx, rx, trace = csv("transmissions"), csv("receptions"), csv("packet_trace")
    for frame in (tx, rx, trace):
        require(frame.trial_id.astype(str).eq(str(trial)).all(), "Mixed trial IDs")
    trace = scored(trace).sort_values("scheduled_offset_s")
    tx = scored(tx).sort_values("scheduled_release_ns")
    require(len(tx) == len(trace) == N and tx.packet_id.is_unique and
            np.array_equal(tx.packet_id, trace.packet_id), "Incomplete or mismatched scheduled slots")
    info = dict(trial_id=trial, repetition=meta["repetition"], condition=meta["condition"])
    require(info["condition"] in CONDITIONS.values() and info["repetition"] in (1, 2, 3), "Design")
    for frame in (tx, trace):
        require(frame.rate_hz.eq(5).all() and frame.repetition.eq(info["repetition"]).all()
                and frame.condition.eq(info["condition"]).all(), "Trial configuration")
    slots = np.arange(N, dtype=np.int64) * STEP
    start = int(tx.scheduled_release_ns.iloc[0])
    require(np.array_equal(tx.scheduled_release_ns - start, slots), "Incorrect 5 Hz grid")
    seconds_match(trace.scheduled_offset_s, slots, "Schedule offsets")
    release = (tx.actual_release_ns.astype("Int64") - start).to_numpy(float, na_value=np.nan)
    sent = flag(trace.host_released).to_numpy()
    require(np.array_equal(sent, np.isfinite(release)) and (release[sent] >= slots[sent]).all()
            and (np.diff(release[sent]) >= 0).all(), "Invalid dispatch")
    seconds_match(trace.actual_release_offset_s, release, "Release offsets")
    seconds_match(trace.dispatch_delay_s, release - slots, "Dispatch delay")
    # Include drain packets by scheduled ID, not reception phase.
    good = rx[flag(rx.valid_payload) & flag(rx.checksum_valid) & rx.packet_id.isin(tx.packet_id)]
    require(good.payload_bytes.eq(128).all() and good.arrival_ns.notna().all(), "Invalid payload/time")
    first = good.groupby("packet_id").arrival_ns.min().astype("Int64").reindex(tx.packet_id)
    arrival = (first - start).to_numpy(float, na_value=np.nan)
    valid = flag(trace.valid).to_numpy()
    require(np.array_equal(valid, first.notna()) and (valid <= sent).all()
            and (arrival[valid] >= release[valid]).all()
            and (arrival[valid] < 1905e9).all(), "Invalid arrival or validity mask")
    seconds_match(trace.arrival_offset_s, arrival, "Arrival offsets")
    seconds_match(trace.application_path_delay_s, arrival - release, "Path delay")
    seconds_match(trace.total_delivery_offset_s, arrival - slots, "Total delay")
    bg = csv("background_traffic")
    sys = csv("system_metrics")
    for col in ("socket_drops", "device_resets"):
        values = sys[col].dropna()
        require(len(values) and values.eq(0).all(), f"Check instrumentation: {col}")
    if "measurement_phase" in bg:
        bg = scored(bg)
    require(bg.submitted_packets.ge(0).all() and bg.interval_duration_s.gt(0).all()
            and np.allclose(bg.groupby("device_id").interval_duration_s.sum(),1900),
            "Incomplete background coverage")
    offered = bg.groupby("device_id").submitted_packets.sum()
    require(len(offered) == 2 and (offered >= 0).all(), "Background device counters")
    require((offered == 0).all() if info["condition"] == "baseline" else (offered > 0).all(),
            "Background workload mismatch")
    require(not bg.duplicated(["device_id","interval_start_ns"]).any(), "Duplicate workload bins")
    active = flag(bg.burst_active)
    duty = bg.loc[active,"interval_duration_s"].sum()/3800
    if info["condition"] == "bursty":
        require(0 < duty < 1, "No alternating burst phases")
    offsets = arrival - slots
    gaps = np.diff(np.r_[0., np.sort(arrival[valid & (arrival < 1900e9)]), 1900e9])
    info.update(scheduled=N, released=int(sent.sum()), delivered=int(valid.sum()),
                valid_fraction=valid.mean(), longest_arrival_gap_s=gaps.max()/1e9,
                offered_mbps=offered.sum()*1024*8/1900/1e6, active_fraction=duty,
                submitted_mbps_peak=(bg.submitted_packets/bg.interval_duration_s).max()*8192/1e6,
                path_p95_ms=np.percentile((arrival-release)[valid],95)/1e6 if valid.any() else np.nan)
    return info, offsets


def audit_archive(path, synthetic=False):
    # Never unpack or execute code supplied in a measurement archive.
    groups = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if "physical_trials" not in name.parts or name.name not in (*FILES, "manifest.json"):
                continue
            require(member.isfile() and 0 <= member.size <= 64*1024**2, "Unexpected archive member")
            group = groups.setdefault(name.parent, {})
            require(len(groups) <= 9 and name.name not in group, "Extra or duplicate trial data")
            group[name.name] = archive.extractfile(member).read()
    traces = {}
    for folder, files in groups.items():
        try:
            info, offsets = audit_trial(files, synthetic)
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
        traces[info["repetition"], info["condition"]] = (info, offsets)
    expected = {(r, c) for r in (1,2,3) for c in CONDITIONS.values()}
    require(set(traces) == expected and len({v[0]["trial_id"] for v in traces.values()}) == 9,
            "Expected nine unique trials in three complete blocks")
    return traces


def receive(a, q, offsets):
    from DigitalTwin.analysis import revision_application_timing as rt

    t = rt.ns(a["time_s"])
    require(len(t) <= 2*len(offsets) and np.allclose(t, np.arange(len(t))*100_000_000,
            atol=1000, rtol=0), "Trace too short or source not on 10 Hz grid")
    source = np.arange(0, len(t), 2)
    delay = offsets[:len(source)]
    good = np.isfinite(delay)
    source = source[good]
    arrival = t[source] + 100_000_000 + np.rint(delay[good]).astype(np.int64)
    order = np.argsort(arrival)
    # Prefix maximum prevents late or simultaneous older packets rewinding the receiver.
    latest = np.r_[-1, np.maximum.accumulate(source[order])]
    index = latest[np.searchsorted(arrival[order], rt.ns(q), side="right")]
    valid = index >= 0
    pose = np.column_stack([a[k][index] for k in
                            ("estimate_east_m", "estimate_north_m", "estimate_heading_rad")])
    age = (rt.ns(q) - t[index])/1e9
    pose[~valid] = np.nan
    age[~valid] = np.nan
    return pose, age, valid


def metrics(a, offsets):
    from DigitalTwin.analysis import revision_application_timing as rt
    from scripts.compare_frozen_task_methods import evaluate
    from scripts.explore_service_diagnostics import motion_metrics

    t = a["time_s"]
    q = rt.query_clock(t, "asynchronous")
    pose, age, valid = receive(a, q, offsets)
    past, _, old_valid = receive(a, q-1, offsets)
    ref = rt.reference_pose(a, q)
    def distance(x, y):
        return np.linalg.norm(x[:, :2]-y[:, :2], axis=1)
    result = evaluate(a, q, pose, age, valid, "buffered_alert")
    result.update(motion_metrics(q, distance(ref, rt.reference_pose(a, q-1)),
                  distance(pose, past), .2, valid & old_valid, t[-1]-.1))
    result["age_p95_s"] = np.percentile(age[valid],95) if valid.any() else np.nan
    result["position_mae_m"] = distance(ref, pose)[valid].mean() if valid.any() else np.nan
    result["evidence"] = int(valid.all() and result["negative_exposure"] > 0 and
        result["on_time"] + result["late"] + result["absent"] > 0 and not result["right_censored"])
    return result


def replay(traces, out):
    from DigitalTwin.analysis import revision_application_timing as rt

    bank = json.loads(rt.DEFAULT_BANK.read_text())
    entries = [e for e in bank["trajectories"] if e["role"] == "outer_test"]
    recordings = {f"{env}{i:02d}" for env in ENVIRONMENTS for i in range(1 if env=="playground" else 3)}
    require(bank["status"] == "complete" and bank["feature_derivative_mode"] == "causal_backward"
            and len(entries) == 30 and {(e["target"], e["seed"]) for e in entries} ==
            {(s,k) for s in recordings for k in (42,1042,2042)}, "Incomplete causal bank")
    rows = []
    for entry in entries:
        a = rt.load_entry(entry)
        for info, offsets in traces.values():
            rows.append(dict(sequence=entry["target"], seed=entry["seed"],
                             **{k:info[k] for k in ("trial_id","condition","repetition")},
                             **metrics(a, offsets)))
    seeds = pd.DataFrame(rows)
    seeds.to_csv(out/"per_seed.csv", index=False)
    keys = ["sequence","repetition","condition","trial_id"]
    grouped = seeds.drop(columns="seed").groupby(keys)
    runs = grouped.mean()
    counts = ["on_time", "late", "absent", "right_censored", "outside_buffer", "negative_exposure"]
    runs[counts] = grouped[counts].sum()
    runs[["qualified","evidence"]] = grouped[["qualified","evidence"]].min()
    runs = runs.reset_index()
    runs.to_csv(out/"per_recording.csv", index=False)
    baseline = runs[runs.condition=="baseline"]
    pairs = runs[runs.condition!="baseline"].merge(baseline, on=["sequence","repetition"],
                 suffixes=("", "_baseline"), validate="many_to_one")
    pairs["outcome"] = np.select([
        (pairs.evidence * pairs.evidence_baseline)==0,
        (pairs.qualified_baseline==1) & (pairs.qualified==1),
        pairs.qualified_baseline==1, pairs.qualified==1],
        ["insufficient_evidence","both_pass","baseline_only","contention_only"], default="both_fail")
    for col in ("late","absent","outside_buffer","balanced_accuracy","age_p95_s","position_mae_m"):
        pairs["delta_"+col] = pairs[col] - pairs[col+"_baseline"]
    pairs.to_csv(out/"paired.csv", index=False)
    pairs.groupby(["condition","repetition","outcome"]).size().unstack(fill_value=0).to_csv(out/"summary.csv")


ENVIRONMENTS = ("building","parking","playground","street")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    require(sha(args.archive) == args.sha256.lower(), "Archive SHA-256 mismatch")
    traces = audit_archive(args.archive)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    network = pd.DataFrame([v[0] for v in traces.values()]).sort_values(["repetition","condition"])
    network.to_csv(out/"network.csv", index=False)
    loads = network.pivot(index="repetition", columns="condition", values="offered_mbps")
    loads["bursty_minus_continuous_pct"] = 100*(loads.bursty/loads.continuous-1)
    loads.to_csv(out/"load_comparison.csv")
    print(network.to_string(index=False))
    if args.evaluate:
        from DigitalTwin.analysis import revision_application_timing as rt

        replay(traces, out)
    manifest = dict(status="complete", archive_sha256=args.sha256, evaluated=args.evaluate,
                    processing_ms=100, rate_hz=5, trials=len(traces), source_bank_sha256=sha(rt.DEFAULT_BANK)
                    if args.evaluate else None, script_sha256=sha(Path(__file__)),
                    files={p.name:sha(p) for p in out.glob("*.csv")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
