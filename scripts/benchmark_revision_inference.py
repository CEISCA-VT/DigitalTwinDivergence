"""Measure single-packet model forward latency on the current CPU.

This measures inference only, with standardized synthetic input windows of the
saved model's exact shape. It excludes feature preparation, I/O and scheduling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from DigitalTwin.analysis.i2nav_v2_full_loso import V2SlowAdditiveYaw
from DigitalTwin.analysis.revision_application_timing import DEFAULT_BANK, ROOT


def run(out, repeats):
    manifest = json.loads(DEFAULT_BANK.read_text(encoding="utf-8"))
    entry = next(e for e in manifest["trajectories"] if e["role"] == "outer_test")
    checkpoint_path = (ROOT / entry["trajectory"]).with_name("v2_slow_additive_yaw.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    torch.set_num_threads(1)
    torch.manual_seed(20261216)
    fast_dim = len(checkpoint["fast_feature_mean"])
    slow_dim = int(checkpoint["slow_feature_dim"])
    model = V2SlowAdditiveYaw(fast_dim, slow_dim).cpu().eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    fast = torch.randn(1, int(checkpoint["fast_window"]), fast_dim)
    slow = torch.randn(1, slow_dim)
    measurements = []
    with torch.inference_mode():
        for _ in range(100):
            model(fast, slow)
        for _ in range(repeats):
            start = perf_counter_ns()
            model(fast, slow)
            measurements.append((perf_counter_ns() - start) / 1e6)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "forward_latency_ms.csv", measurements, delimiter=",", header="latency_ms", comments="")
    result = dict(checkpoint=str(checkpoint_path.relative_to(ROOT)),
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  platform=platform.platform(), processor=platform.processor(), torch_version=torch.__version__,
                  device="cpu", threads=1, warmup=100, repeats=repeats,
                  input="fixed synthetic standardized tensors; exact saved model dimensions; batch size one",
                  fast_shape=list(fast.shape), slow_shape=list(slow.shape),
                  median_ms=float(np.median(measurements)), p95_ms=float(np.quantile(measurements, .95)),
                  p99_ms=float(np.quantile(measurements, .99)), max_ms=float(np.max(measurements)),
                  measurement_scope="model forward only; excludes preprocessing, sensor I/O, queueing and networking")
    (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_inference_benchmark")
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    run(args.output, args.repeats)
