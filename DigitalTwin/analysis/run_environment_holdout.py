"""Resumable source-bank training with whole environments excluded upstream.

The full design has 120 V1 -> V2 pipelines: four environments, ten target
recordings per environment, and three model seeds. This is a separate bank.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from DigitalTwin.analysis import run_doubly_nested_loso as nested

ROOT = nested.REPO
ENVIRONMENTS = {key: tuple(s for s in nested.SEQUENCES if s.startswith(key))
                for key in ("building", "parking", "playground", "street")}


def tasks():
    return [nested.Task(environment, "outer_test" if target in held else "qualification_train",
                        target, seed, None)
            for environment, held in ENVIRONMENTS.items()
            for target in nested.SEQUENCES for seed in nested.DEFAULT_SEEDS]


def exclusions(task):
    return tuple(s for s in ENVIRONMENTS[task.outer] if s != task.target)


def commands(args, task):
    first, second = nested.commands(args, task)
    extra = exclusions(task)
    if extra:
        first.extend(["--additional-excluded-sequences", *extra])
        second.extend(["--additional-excluded-sequences", *extra])
    return first, second


def audit(args, task):
    paths = nested.task_paths(args.output_dir, task)
    if not nested.v1_complete(paths, task, "causal_backward") or not nested.v2_complete(paths, task, "causal_backward"):
        raise ValueError(f"Incomplete pipeline: {task.task_id}")
    split = nested.read_json(paths["v1_split"])[0]
    matches = nested.v2_manifests(paths, task)
    path, manifest = matches[0]
    excluded = set(ENVIRONMENTS[task.outer]) | {task.target}
    expected = set(nested.SEQUENCES) - excluded
    for train, validation, normalization, selection in (
        (split["train"], split["validation"], split["normalization_fit_sequences"], split["checkpoint_selection_sequences"]),
        (manifest["training_names"], manifest["validation_names"], manifest["normalization_fit_sequences"],
         manifest["checkpoint_selection_sequences"])):
        if set(train) & set(validation) or set(train + validation) != expected:
            raise AssertionError("Incorrect environment-excluded split")
        if set(train) != set(normalization) or set(validation) != set(selection):
            raise AssertionError("Normalization/checkpoint provenance mismatch")
    if set(split.get("additional_excluded_sequences", [])) != set(exclusions(task)):
        raise AssertionError("Missing V1 environment-exclusion provenance")
    if set(manifest.get("additional_excluded_sequences", [])) != set(exclusions(task)):
        raise AssertionError("Missing V2 environment-exclusion provenance")
    trajectory = path.with_name("v2_evaluated_trajectory.csv")
    return dict(outer_environment=task.outer, role=task.role, target=task.target, seed=task.seed,
                excluded_sequences=sorted(excluded), training=split["train"], validation=split["validation"],
                trajectory=nested.portable_path(trajectory), sha256=nested.sha256_file(trajectory), status="PASS")


def run(args):
    args.output_dir = args.output_dir.resolve()
    args.feature_derivative_mode = "causal_backward"
    args.dataset_root = args.dataset_root.resolve()
    args.frozen_v1_dir = args.frozen_v1_dir.resolve()
    commit, dirty = nested.repository_state()
    if dirty and not args.allow_dirty and not args.dry_run:
        raise ValueError("Commit code or explicitly use --allow-dirty; source hashes are recorded either way")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), ROOT / "DigitalTwin/analysis/i2nav_loso_ablation.py",
                    ROOT / "DigitalTwin/analysis/i2nav_v2_full_loso.py", Path(nested.__file__)]
    config = dict(schema="environment_excluded_v1", commit=commit, dirty=dirty,
                  source_sha256={str(p.relative_to(ROOT)): nested.sha256_file(p) for p in source_paths},
                  environments=ENVIRONMENTS, seeds=nested.DEFAULT_SEEDS,
                  dataset_root=str(args.dataset_root), derivative_mode="causal_backward",
                  statistics="four held-out environment groups; three seeds aggregated within physical recording")
    config_path = args.output_dir / "configuration.json"
    if config_path.exists() and nested.read_json(config_path) != json.loads(json.dumps(config)):
        raise ValueError("Output contains a different experiment configuration")
    nested.write_json(config_path, config)
    design = tasks()
    selected = [t for t in design if t.outer in args.environments and t.seed in args.seeds]
    if args.max_tasks is not None:
        selected = selected[:args.max_tasks]
    nested.write_json(args.output_dir / "task_ledger.json", dict(expected_tasks=len(design),
        tasks=[dict(**asdict(t), task_id=t.task_id, exclusions=exclusions(t)) for t in design]))
    if args.dry_run:
        nested.write_json(args.output_dir / "dry_run_commands.json", [dict(task=asdict(t), commands=commands(args, t))
                                                                    for t in selected])
        print(f"Dry run: {len(selected)} selected / {len(design)} full-design pipelines")
        return
    preflight = nested.causal_feature_preflight()
    nested.write_json(args.output_dir / "causal_no_lookahead_preflight.json", preflight)
    if not preflight["passed"]:
        raise AssertionError("No-lookahead preflight failed")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    for number, task in enumerate(selected, 1):
        paths = nested.task_paths(args.output_dir, task)
        paths["log"].parent.mkdir(parents=True, exist_ok=True)
        print(f"[{number}/{len(selected)}] {task.task_id}", flush=True)
        started = time.monotonic()
        first, second = commands(args, task)
        for stage, command, complete in (("V1", first, nested.v1_complete(paths, task, "causal_backward")),
                                          ("V2", second, nested.v2_complete(paths, task, "causal_backward"))):
            if complete:
                continue
            with paths["log"].open("a", encoding="utf-8") as log:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                log.write(f"\n{stage} subprocess exit code: {code}\n")
            if code:
                raise RuntimeError(f"{stage} failed with exit code {code}: {paths['log']}")
        row = audit(args, task)
        row["elapsed_s"] = time.monotonic() - started
        nested.write_json(paths["parent"] / f"environment_audit_seed{task.seed}.json", row)
        print(f"  PASS, {row['elapsed_s']:.1f}s", flush=True)
    audited = []
    for task in design:
        paths = nested.task_paths(args.output_dir, task)
        if nested.v2_complete(paths, task, "causal_backward"):
            audited.append(audit(args, task))
    complete = len(audited) == len(design)
    nested.write_json(args.output_dir / "full_audit.json", dict(complete=complete, expected_tasks=len(design),
                                                             verified_tasks=len(audited), rows=audited))
    nested.write_json(args.output_dir / "merged_manifest.json", dict(study="environment_holdout", status="complete" if complete else "partial",
        feature_derivative_mode="causal_backward", expected_total_tasks=len(design),
        verified_trajectories=len(audited), environments=ENVIRONMENTS, trajectories=audited))
    print(f"Verified {len(audited)}/{len(design)} pipelines", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=ROOT / "public_datasets/im2nav")
    p.add_argument("--frozen-v1-dir", type=Path, default=ROOT / "results/i2nav_v1_frozen")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/environment_holdout_causal")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--environments", nargs="+", choices=ENVIRONMENTS, default=list(ENVIRONMENTS))
    p.add_argument("--seeds", nargs="+", type=int, choices=nested.DEFAULT_SEEDS, default=list(nested.DEFAULT_SEEDS))
    p.add_argument("--max-tasks", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
