"""Resumable whole-flight LOSO training for EuRoC increment corrections."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from DigitalTwin.analysis import euroc_data as data


def split(test):
    if test not in data.FLIGHTS:
        raise ValueError("Unknown full-pose flight")
    validation = data.FLIGHTS[(data.FLIGHTS.index(test) + 1) % len(data.FLIGHTS)]
    return dict(test=test, train=[f for f in data.FLIGHTS if f not in (test, validation)],
                validation=[validation])


def tasks():
    return [dict(test=f, seed=s, task_id=f"test-{f}__seed-{s}") for f in data.FLIGHTS for s in data.SEEDS]


def prepared_path(prepared, flight):
    return Path(prepared) / flight


def validate_prepared(prepared, flight):
    path = prepared_path(prepared, flight)
    meta = data.load_json(path / "preparation.json")
    if meta.get("schema") != "euroc_prepared_v1" or not meta.get("complete") or meta.get("flight") != flight or meta["audit"]["status"] != "audited":
        raise ValueError(f"Complete, audited flight preparation required: {flight}")
    if meta["frontend_source_sha256"] != data.digest(data.ROOT / "DigitalTwin/analysis/euroc_frontend.py") or meta["data_source_sha256"] != data.digest(Path(data.__file__)):
        raise ValueError("Preparation code changed; regenerate under a new output directory")
    for name, expected in meta["artifacts"].items():
        if data.digest(path / name) != expected:
            raise ValueError(f"Prepared artifact hash mismatch: {flight}/{name}")
    return meta


def sensor_data(prepared, flight):
    with np.load(prepared_path(prepared, flight) / "sensor_features.npz", allow_pickle=False) as source:
        return {k: source[k].copy() for k in source.files}


def training_targets(prepared, flight, scale):
    source = sensor_data(prepared, flight)
    with np.load(prepared_path(prepared, flight) / "reference.npz", allow_pickle=False) as ref:
        poses, observable = ref["source_pose"], ref["source_observable"]
    n = len(poses)
    target = np.zeros((n, 6))
    valid = np.zeros(n, bool)
    ids = np.flatnonzero(observable[1:] & observable[:-1] & source["sensor_valid"][1:]) + 1
    if len(ids):
        relative = np.linalg.inv(poses[ids-1]) @ poses[ids]
        dt = source["features"][ids, 0]
        target[ids, :3] = (relative[:, :3, 3] - source["delta"][ids, :3, 3]) / dt[:, None]
        rotation_residual = np.swapaxes(source["delta"][ids, :3, :3], 1, 2) @ relative[:, :3, :3]
        target[ids, 3:] = Rotation.from_matrix(rotation_residual).as_rotvec() / dt[:, None]
        valid[ids] = np.isfinite(target[ids]).all(axis=1)
    return source, target / scale, valid


def windows(features, history, indices=None):
    indices = np.arange(len(features)) if indices is None else np.asarray(indices)
    padded = np.pad(features, ((history-1, 0), (0, 0)), mode="edge")
    return np.stack([padded[i:i+history] for i in indices]).astype(np.float32)


class WindowDataset(Dataset):
    def __init__(self, sources, mean, std, history):
        self.arrays = []
        for source, target, valid in sources:
            features = ((source["features"] - mean) / std).astype(np.float32)
            ids = np.flatnonzero(valid & (np.arange(len(valid)) >= history-1))
            self.arrays.append((features, target.astype(np.float32), ids))
        self.lookup = [(flight, int(i)) for flight, (_, _, ids) in enumerate(self.arrays) for i in ids]
        self.history = history
        if not self.lookup:
            raise ValueError("No valid training/reference windows")

    def __len__(self):
        return len(self.lookup)

    def __getitem__(self, index):
        flight, i = self.lookup[index]
        features, target, _ = self.arrays[flight]
        return features[i-self.history+1:i+1], target[i]


class CorrectionGRU(nn.Module):
    def __init__(self, inputs, hidden, layers):
        super().__init__()
        self.gru = nn.GRU(inputs, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        output, _ = self.gru(x)
        return torch.tanh(self.head(output[:, -1]))


def fit_candidate(train, validation, settings, hidden, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = CorrectionGRU(train.arrays[0][0].shape[1], hidden, settings["layers"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=settings["batch_size"], shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(validation, batch_size=512, shuffle=False, num_workers=0)
    best, best_weights, best_epoch, stale, history = float("inf"), None, 0, 0, []
    for epoch in range(settings["epochs"]):
        model.train()
        training_loss, count = 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            training_loss += float(loss.detach()) * len(x)
            count += len(x)
        model.eval()
        total, n = 0., 0
        with torch.no_grad():
            for x, y in val_loader:
                prediction = model(x.to(device))
                total += float(nn.functional.mse_loss(prediction, y.to(device), reduction="sum"))
                n += y.numel()
        score = total/n
        history.append(dict(epoch=epoch+1, training_loss=training_loss/count, validation_loss=score))
        print(f"  hidden={hidden} epoch={epoch+1} train={training_loss/count:.6f} val={score:.6f}", flush=True)
        if score < best - 1e-8:
            best, best_epoch, stale = score, epoch+1, 0
            best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    return best_weights, best, best_epoch, history


def corrections(model, features, mean, std, history, device):
    """Trailing windows and individual latency measurements; references are absent."""
    model.eval()
    x = (features - mean)/std
    result, timings = [], []
    with torch.no_grad():
        warm = torch.from_numpy(windows(x, history, [0])).to(device)
        for _ in range(10):
            model(warm)
        for i in range(len(x)):
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            tensor = torch.from_numpy(windows(x, history, [i])).to(device)
            prediction = model(tensor).cpu().numpy()[0]
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            timings.append(time.perf_counter()-start)
            result.append(prediction)
    return np.array(result), np.array(timings)


def rollout(delta, correction, scale, initial_pose, dt):
    poses = np.repeat(np.eye(4)[None], len(delta), axis=0)
    poses[0] = initial_pose
    for i in range(1, len(delta)):
        step = delta[i].copy()
        step[:3, 3] += correction[i, :3]*scale[:3]*dt[i]
        step[:3, :3] = step[:3, :3] @ Rotation.from_rotvec(correction[i, 3:]*scale[3:]*dt[i]).as_matrix()
        poses[i] = poses[i-1] @ step
    return poses


def availability(stamps, frontend_elapsed, inference_elapsed, config):
    """Two serial workers, sensor capture allowance, and measured execution floors."""
    result = np.zeros(len(stamps), np.int64)
    frontend_free, correction_free = 0, 0
    for i, stamp in enumerate(stamps):
        capture = int(stamp) + int(round(config["capture_allowance_ms"]*1e6))
        service = max(float(frontend_elapsed[i]), config["minimum_frontend_compute_ms"]/1000)
        frontend_free = max(capture, frontend_free) + int(np.ceil(service*1e9))
        correction_free = max(frontend_free, correction_free) + int(np.ceil(inference_elapsed[i]*1e9))
        result[i] = correction_free
    return result


def fit_task(prepared, output, task, config, signature):
    started = time.perf_counter()
    roles = split(task["test"])
    settings = config["training"]
    scale = np.array([settings["translation_correction_mps"]]*3 + [settings["rotation_correction_radps"]]*3)
    training = [training_targets(prepared, f, scale) for f in roles["train"]]
    validation = [training_targets(prepared, f, scale) for f in roles["validation"]]
    fit_features = np.concatenate([s[0]["features"][s[0]["sensor_valid"]] for s in training])
    mean, std = fit_features.mean(axis=0), np.maximum(fit_features.std(axis=0), 1e-5)
    train_data = WindowDataset(training, mean, std, settings["history_samples"])
    val_data = WindowDataset(validation, mean, std, settings["history_samples"])
    candidates = []
    best = None
    for hidden in settings["hidden_candidates"]:
        state, score, epoch, history = fit_candidate(train_data, val_data, settings, hidden, task["seed"], signature["device"])
        candidates.append(dict(hidden=hidden, best_epoch=epoch, validation_loss=score, history=history))
        if best is None or (score, hidden) < (best[0], best[1]):
            best = (score, hidden, state, epoch)
    score, hidden, state, epoch = best
    model = CorrectionGRU(len(mean), hidden, settings["layers"]).to(signature["device"])
    model.load_state_dict(state)
    # Test-time inference reads only sensor features and the one declared initial pose.
    test = sensor_data(prepared, task["test"])
    correction, timing = corrections(model, test["features"], mean, std, settings["history_samples"], signature["device"])
    initial = data.load_json(prepared_path(prepared, task["test"]) / "initial_pose.json")
    poses = rollout(test["delta"], correction, scale, np.array(initial["pose"]), test["features"][:, 0])
    baseline = rollout(test["delta"], np.zeros_like(correction), scale, np.array(initial["pose"]), test["features"][:, 0])
    ready = availability(test["timestamp_ns"], test["frontend_elapsed_s"], timing, config)
    folder = Path(output) / task["task_id"]
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(state=state, hidden=hidden, layers=settings["layers"], mean=mean.tolist(), std=std.tolist(),
                      scale=scale.tolist(), history=settings["history_samples"], split=roles, seed=task["seed"])
    torch.save(checkpoint, folder / "model.pt")
    np.savez_compressed(folder / "trajectory.npz", timestamp_ns=test["timestamp_ns"], availability_ns=ready,
        pose=poses, baseline_pose=baseline, sensor_valid=test["sensor_valid"], correction=correction,
        inference_elapsed_s=timing)
    manifest = dict(schema="euroc_task_v1", status="complete", task=task, split=roles,
        normalization_flights=roles["train"], checkpoint_selection_flights=roles["validation"],
        reference_at_inference="one initial body pose only", signature=signature,
        selected_hidden=hidden, validation_loss=score, selected_epoch=epoch, candidates=candidates,
        training_windows=len(train_data), validation_windows=len(val_data), elapsed_s=time.perf_counter()-started,
        availability="capture allowance + serial frontend with measured compute floor + serial correction inference",
        inference_median_ms=float(np.median(timing)*1000), inference_p95_ms=float(np.quantile(timing,.95)*1000),
        artifacts={name:data.digest(folder / name) for name in ("model.pt", "trajectory.npz")})
    data.save_json(folder / "manifest.json", manifest)


def audit_task(folder, task, signature, prepared):
    manifest = data.load_json(Path(folder) / "manifest.json")
    roles = split(task["test"])
    if manifest.get("status") != "complete" or manifest.get("signature") != signature or manifest.get("task") != task:
        raise ValueError("Task configuration/provenance mismatch")
    if manifest.get("split") != roles or manifest.get("normalization_flights") != roles["train"] or manifest.get("checkpoint_selection_flights") != roles["validation"]:
        raise ValueError("Test exposure in fitted split or preprocessing")
    for name, expected in manifest["artifacts"].items():
        if data.digest(Path(folder) / name) != expected:
            raise ValueError(f"Output hash mismatch: {folder}/{name}")
    with np.load(Path(folder)/"trajectory.npz") as trajectory:
        if len(trajectory["timestamp_ns"]) < 100 or not np.isfinite(trajectory["pose"]).all():
            raise ValueError("Invalid or truncated trajectory")
        if np.any(trajectory["availability_ns"] < trajectory["timestamp_ns"]) or np.any(np.diff(trajectory["timestamp_ns"]) <= 0):
            raise ValueError("Noncausal trajectory timestamps")
        sensor = sensor_data(prepared, task["test"])
        initial = np.array(data.load_json(prepared_path(prepared, task["test"])/"initial_pose.json")["pose"])
        scale_settings = signature["config"]["training"]
        scale = np.array([scale_settings["translation_correction_mps"]]*3+[scale_settings["rotation_correction_radps"]]*3)
        if not np.array_equal(trajectory["timestamp_ns"], sensor["timestamp_ns"]) or not np.array_equal(trajectory["sensor_valid"],sensor["sensor_valid"]):
            raise ValueError("Output does not cover the prepared sensor timeline")
        if not np.isfinite(trajectory["correction"]).all() or np.max(np.abs(trajectory["correction"])) > 1+1e-6:
            raise ValueError("Correction exceeds declared bounds")
        replay = rollout(sensor["delta"],trajectory["correction"],scale,initial,sensor["features"][:,0])
        baseline = rollout(sensor["delta"],np.zeros_like(trajectory["correction"]),scale,initial,sensor["features"][:,0])
        if not np.allclose(replay,trajectory["pose"],atol=1e-10,rtol=0) or not np.allclose(baseline,trajectory["baseline_pose"],atol=1e-10,rtol=0):
            raise ValueError("Independent increment replay disagrees with saved poses")
        ready = availability(sensor["timestamp_ns"],sensor["frontend_elapsed_s"],trajectory["inference_elapsed_s"],signature["config"])
        if not np.array_equal(ready,trajectory["availability_ns"]):
            raise ValueError("Availability cannot be reconstructed from measured component costs")
    return dict(**task, status="PASS", independent_replay=True, manifest_sha256=data.digest(Path(folder)/"manifest.json"))


def run(args):
    config = data.load_json(args.config)
    if tuple(config["flights"]) != data.FLIGHTS or tuple(config["seeds"]) != data.SEEDS:
        raise ValueError("This bank requires all six prescribed flights and three seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.audit_prepared:
        rows = []
        for flight in data.FLIGHTS:
            meta = validate_prepared(args.prepared, flight)
            if meta["audit"]["reference"] != "provider state_groundtruth_estimate0; Vicon/IMU batch solution with time offset estimation":
                raise ValueError(f"Unexpected reference policy in {flight}")
            source = sensor_data(args.prepared, flight)
            stamps = source["timestamp_ns"]
            if np.any(np.abs(np.diff(stamps)/1e9 - .1) > .001):
                raise ValueError(f"Nonuniform 10-Hz source timeline: {flight}")
            rows.append(dict(flight=flight, frames=meta["frames"],
                duration_s=meta["duration_s"], imu_only_frames=meta["imu_only_frames"],
                preparation_sha256=data.digest(args.prepared/flight/"preparation.json")))
        data.save_json(args.output/"preparation_audit.json", dict(schema="euroc_preparation_audit_v1",
            complete=True, reference=config["reference"], flights=rows,
            code_sha256=data.source_hashes(), config_sha256=data.digest(args.config)))
        print("Verified six complete, aligned-reference 10-Hz flight preparations")
        return
    selected = tasks()[:1] if args.smoke else tasks()
    if args.dry_run:
        data.save_json(args.output / "dry_run.json", dict(status="design_only", expected_tasks=18,
            selected=selected, splits=[split(f) for f in data.FLIGHTS], config=config,
            source_sha256=data.source_hashes()))
        print("Design verified: 18 outer-flight/seed tasks; two training candidates per task")
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads)
    preparations = {f:validate_prepared(args.prepared, f) for f in data.FLIGHTS}
    signature = dict(config=config, source_sha256=data.source_hashes(),
        prepared_sha256={f:data.digest(args.prepared / f / "preparation.json") for f in data.FLIGHTS},
        device=args.device, torch=str(torch.__version__), numpy=np.__version__,
        cpu_threads=args.cpu_threads, hardware=dict(platform=platform.platform(), processor=platform.processor(),
            gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
            cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()))
    signature_path = args.output / "configuration.json"
    if signature_path.exists() and data.load_json(signature_path) != signature:
        raise ValueError("Existing bank has another code/config/data signature; use a new output directory")
    data.save_json(signature_path, signature)
    for number, task in enumerate(selected, 1):
        folder = args.output/task["task_id"]
        print(f"[{number}/{len(selected)}] {task['task_id']}", flush=True)
        if (folder/"manifest.json").exists():
            audit_task(folder, task, signature, args.prepared)
            continue
        fit_task(args.prepared, args.output, task, config, signature)
        audit_task(folder, task, signature, args.prepared)
    verified = [audit_task(args.output/t["task_id"], t, signature, args.prepared) for t in tasks()
                if (args.output/t["task_id"]/"manifest.json").exists()]
    data.save_json(args.output/"full_audit.json", dict(schema="euroc_bank_v1", complete=len(verified)==18,
        expected_tasks=18, verified_tasks=len(verified), rows=verified, signature=signature,
        preparations={f:dict(frames=p["frames"], duration_s=p["duration_s"]) for f,p in preparations.items()}))
    print(f"Verified {len(verified)}/18 tasks", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=data.ROOT/"results/euroc_prepared_aligned")
    p.add_argument("--output", type=Path, default=data.ROOT/"results/euroc_loso")
    p.add_argument("--config", type=Path, default=data.ROOT/"configs/euroc_study.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="One outer-flight/seed task; all development flights still required")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--audit-prepared", action="store_true", help="CPU-only six-flight preparation audit; no training")
    run(p.parse_args())


if __name__ == "__main__":
    main()
