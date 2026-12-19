"""Audit i2Nav GNSS registration and matched-time source/receiver position error."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import i2nav_adaptive_q_baseline as gnss_base
from DigitalTwin.analysis import revision_application_timing as i2nav
from DigitalTwin.analysis import euroc_data
from DigitalTwin.analysis import euroc_evaluate
from scripts.evaluate_euroc_vio import source_from_csv


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_error(error: np.ndarray) -> dict:
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Invalid matched position errors")
    return dict(mean_position_error_m=float(error.mean()),
                median_position_error_m=float(np.median(error)),
                p95_position_error_m=float(np.quantile(error, .95)))


def i2nav_rows(manifest: Path) -> tuple[list[dict], list[dict]]:
    bank = json.loads(manifest.read_text(encoding="utf-8"))
    if bank.get("status") != "complete" or bank.get("feature_derivative_mode") != "causal_backward":
        raise ValueError("Expected complete causal i2Nav bank")
    entries = [entry for entry in bank["trajectories"] if entry["role"] == "outer_test"]
    if len(entries) != 30 or len({(e["target"], e["seed"]) for e in entries}) != 30:
        raise ValueError("Expected 30 distinct outer-test trajectories")
    files = {item.name: item for item in gnss_base.discover_files(ROOT / "public_datasets/im2nav")}
    rows, anchors = [], []
    for entry in entries:
        path = ROOT / entry["trajectory"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Trajectory hash mismatch: {path}")
        a = i2nav.load_entry(entry)
        q = i2nav.query_clock(a["time_s"], "asynchronous")
        reference = i2nav.reference_pose(a, q)
        stages = (
            ("sensor_timestamp_upper_bound", 10, 0, 0),
            ("source_ready_100ms", 10, 0, 100),
            ("receiver_5hz_50ms", 5, 50, 100),
            ("receiver_2hz_200ms", 2, 200, 100),
        )
        sample = {}
        prior_ref = i2nav.reference_pose(a, q-1.)
        for stage, rate, delay, processing in stages:
            pose, age, valid = i2nav.receiver_pose(a, q, rate, delay, processing, "hold")
            old, _, old_valid = i2nav.receiver_pose(a, q-1., rate, delay, processing, "hold")
            sample[stage] = (pose, old, age, valid & old_valid)
        use = (q >= 30)
        for _, _, _, valid in sample.values():
            use &= valid
        for stage, _, _, _ in stages:
            pose, old, age, _ = sample[stage]
            error = np.linalg.norm(pose[use, :2] - reference[use, :2], axis=1)
            local = np.linalg.norm(i2nav.relative_pose(old[use], pose[use])[:, :2] -
                                   i2nav.relative_pose(prior_ref[use], reference[use])[:, :2], axis=1)
            rows.append(dict(platform="i2Nav", unit=entry["target"], seed=entry["seed"],
                             stage=stage, query_count=int(use.sum()), mean_age_s=float(age[use].mean()),
                             mean_local_1s_error_m=float(local.mean()), **summarize_error(error)))
        if entry["seed"] != 42:
            continue
        f = files[entry["target"]]
        gt = gnss_base.load_groundtruth(f.groundtruth)
        prepared = gnss_base.load_gnss(f.gnss, gt, sigma_max_m=10., anchor_count=1)
        if prepared is None:
            anchors.append(dict(sequence=f.name, gnss_source="NONE", anchor_offset_s=np.nan,
                                anchor_after_source_start=False, reference_used_for_registration=False))
            continue
        raw = gnss_base.sorted_unique_by_time(gnss_base.read_numeric_table(f.gnss, min_cols=7))
        finite = np.isfinite(raw[:, [0, 1, 2, 4, 5]]).all(axis=1)
        valid = finite & (np.hypot(raw[:, 4], raw[:, 5]) <= 10.)
        anchor_t = float(raw[np.flatnonzero(valid)[0], 0])
        source_t = float(pd.read_csv(path, usecols=["time_s"], nrows=1).time_s.iloc[0])
        anchors.append(dict(sequence=f.name, gnss_source=f.gnss_source,
                            anchor_offset_s=anchor_t-source_t,
                            anchor_after_source_start=bool(anchor_t > source_t + 1e-6),
                            reference_used_for_registration=True,
                            gnss_file_rows=len(prepared["t"])))
    return rows, anchors


def euroc_rows(exports: Path, prepared: Path) -> list[dict]:
    provenance = json.loads((exports / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("replay_mode") != "causal_realtime_1x" or provenance.get("ground_truth_subscription") != "none":
        raise ValueError("OpenVINS capture provenance is not causal/no-reference")
    rows = []
    for flight in euroc_data.FLIGHTS:
        source, _ = source_from_csv(exports / f"{flight}.csv", prepared, flight)
        with np.load(prepared / flight / "reference.npz") as bundle:
            ref = {name: bundle[name] for name in bundle.files}
        stamps = source["timestamp_ns"]
        relative = np.arange(0, (int(stamps[-1])-int(stamps[0]))/1e9-.1, .1)
        relative += np.random.default_rng(20261216).uniform(0, .1, len(relative))
        q = int(stamps[0]) + np.rint(relative*1e9).astype(np.int64)
        truth, ref_valid = euroc_data.interpolate_reference(ref["timestamp_ns"], ref["pose"],
                                                             ref["valid_intervals"], q)
        old_truth, old_ref_valid = euroc_data.interpolate_reference(ref["timestamp_ns"], ref["pose"],
                                                                     ref["valid_intervals"], q-int(1e9))
        stages = (
            ("sensor_timestamp_upper_bound", 10, 0, stamps),
            ("source_ready_measured", 10, 0, source["availability_ns"]),
            ("receiver_5hz_50ms", 5, 50, source["availability_ns"]),
            ("receiver_2hz_200ms", 2, 200, source["availability_ns"]),
        )
        sample = {}
        for stage, rate, delay, availability in stages:
            condition = dict(rate_hz=rate, delay_ms=delay)
            pose, available, age = euroc_evaluate.held_pose(stamps, availability, source["pose"],
                                                             source["sensor_valid"], q, condition, "hold")
            old, old_available, _ = euroc_evaluate.held_pose(stamps, availability, source["pose"],
                                                              source["sensor_valid"], q-int(1e9), condition, "hold")
            sample[stage] = (pose, old, age, available & old_available)
        use = ref_valid & old_ref_valid & (relative >= 3.)
        for _, _, _, available in sample.values():
            use &= available
        for stage, _, _, _ in stages:
            pose, old, age, _ = sample[stage]
            error = np.linalg.norm(pose[use, :3, 3] - truth[use, :3, 3], axis=1)
            local_est = np.linalg.inv(old[use]) @ pose[use]
            local_ref = np.linalg.inv(old_truth[use]) @ truth[use]
            local = np.linalg.norm(local_est[:, :3, 3]-local_ref[:, :3, 3], axis=1)
            rows.append(dict(platform="EuRoC OpenVINS", unit=flight, seed="", stage=stage,
                             query_count=int(use.sum()), mean_age_s=float(age[use].mean()),
                             mean_local_1s_error_m=float(local.mean()), **summarize_error(error)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/source_receiver_revision_audit")
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise ValueError(f"Use a fresh output directory: {out}")
    i2nav_manifest = ROOT / "results/doubly_nested_causal_loso_slurm/merged_manifest.json"
    exports = ROOT / "results/euroc_openvins_export"
    prepared = ROOT / "results/euroc_prepared_aligned"
    irows, anchors = i2nav_rows(i2nav_manifest)
    rows = irows + euroc_rows(exports, prepared)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "matched_position_error.csv", index=False)
    pd.DataFrame(anchors).to_csv(out / "gnss_registration.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(dict(status="complete",
        i2nav_manifest_sha256=digest(i2nav_manifest),
        openvins_provenance_sha256=digest(exports / "provenance.json"),
        openvins_capture_sha256={flight: digest(exports / f"{flight}.csv") for flight in euroc_data.FLIGHTS},
        gnss_file_sha256={item.name: digest(item.gnss) for item in gnss_base.discover_files(ROOT / "public_datasets/im2nav") if item.gnss},
        comparison="Within-platform same asynchronous observable query subset and reference; initial 30 s excluded on i2Nav and 3 s on EuRoC",
        i2nav_processing="100 ms declared assumption, not a measured source latency",
        openvins_processing="measured callback-mapped release time",
        outputs={p.name: digest(p) for p in out.glob("*.csv")}), indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).groupby(["platform", "stage"])["mean_position_error_m"].mean().to_string())
    print(pd.DataFrame(anchors).to_string(index=False))


if __name__ == "__main__":
    main()
