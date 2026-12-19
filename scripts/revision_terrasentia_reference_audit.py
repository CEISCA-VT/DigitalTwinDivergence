"""Audit distinct TerraSentia GNSS references and sensor clock compatibility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_terrasentia_reference_audit"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, clock_rows = [], []
    for folder in sorted((ROOT / "public_datasets/aifarms/processed").iterdir()):
        metadata_path = folder / "extraction_manifest.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        streams = {}
        for name in ("gps", "imu", "motors", "reference_ekf"):
            path = folder / f"{name}.csv"
            expected = metadata["streams"][name]["sha256"]
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Extraction hash mismatch: {path}")
            frame = pd.read_csv(path)
            streams[name] = frame
            bag = frame.bag_timestamp_ns.to_numpy(np.int64) / 1e9
            header = frame.timestamp_ns.to_numpy(np.int64) / 1e9
            offset = bag - header
            clock_rows.append(dict(sequence=folder.name, stream=name, rows=len(frame), sha256=actual,
                median_bag_minus_header_s=float(np.median(offset)),
                p95_bag_minus_header_s=float(np.quantile(offset, .95)),
                offset_p95_minus_p05_s=float(np.quantile(offset, .95) - np.quantile(offset, .05)),
                bag_monotone=bool(np.all(np.diff(bag) > 0)),
                median_bag_interval_s=float(np.median(np.diff(bag)))))
        gps = streams["gps"]
        good = (np.isfinite(gps[["latitude", "longitude", "horizontal_accuracy"]]).all(axis=1)
                & gps.latitude.abs().gt(.01) & gps.longitude.abs().gt(.01)
                & gps.horizontal_accuracy.gt(0) & gps.horizontal_accuracy.le(.05))
        stamps = gps.loc[good, "bag_timestamp_ns"].to_numpy(np.int64) / 1e9
        rows.append(dict(sequence=folder.name, gnss_rows=len(gps), quality_rows=int(good.sum()),
            quality_fraction=float(good.mean()),
            nominal_horizontal_accuracy_median_m=float(gps.loc[good, "horizontal_accuracy"].median()),
            nominal_horizontal_accuracy_p95_m=float(gps.loc[good, "horizontal_accuracy"].quantile(.95)),
            largest_quality_gnss_gap_s=float(np.max(np.diff(stamps))) if len(stamps) > 1 else np.nan,
            nominal_heading_valid_fraction=float(gps.heading_accuracy.lt(10).mean()),
            primary_position_reference="separate /terrasentia/full_gps measurement stream",
            rtk_fix_status="not exported; high reported precision alone does not establish RTK fix status",
            estimated_ekf_not_required_for_position=True,
            next_step="position-only feasibility study using causal bag-arrival-time sensor inputs; audit motor units/frame before training"))
    pd.DataFrame(rows).to_csv(OUT / "reference_quality.csv", index=False)
    pd.DataFrame(clock_rows).to_csv(OUT / "clock_audit.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", sequences=len(rows),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        correction_to_earlier_audit="EKF is not the only local reference; separate GNSS measurements are available",
        next_protocol="bag arrival times permit causal input availability; header clocks must not be mixed without correction",
        unresolved="GNSS absolute error/fix status, body yaw semantics and wheel-speed units require documentation"), indent=2)
        + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
