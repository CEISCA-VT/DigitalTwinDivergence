# Falcon environment-holdout run

This is a new past-only source bank, separate from the previous 300-pipeline
doubly nested recording-LOSO bank. No original results are overwritten.

## Design

- Four held-out environment groups: building, parking, playground, street.
- Ten target recordings per group and three seeds: 42, 1042, 2042.
- 120 V1-to-V2 training pipelines, not 120 individual training stages.
- The outer environment is absent from training, normalization, validation, and
  checkpoint selection. Each development target is additionally excluded from
  its own source-model fitting.
- Three seeds are combined within each recording. The four environment groups
  are not assumed to represent four different robot platforms.
- Source derivatives use backward differences. Post-run screening uses the
  existing aligned 10-Hz query evaluator with 100-ms processing delay; this
  experiment is not the separate asynchronous-query sensitivity study.
- Inner recording holdouts select screening cutoffs without outer-environment
  labels. The surface, service identity, common delivery, age-only, motion
  logistic, service-specific logistic, and service-specific tree are evaluated.

## Pull and submit from the login node

```bash
cd "$HOME/DigitalTwinDivergence"
git pull --ff-only origin main
module load Miniforge3/25.11.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate digitaltwin-a30
python -c "import torch,numpy,pandas,scipy,sklearn; from scripts import evaluate_environment_holdout; print('Dependencies OK')"
PYTHON_BIN="$HOME/.conda/envs/digitaltwin-a30/bin/python" \
sbatch --account=ceisca-allocation --partition=a30_normal_q \
  --qos=fal_a30_normal_base scripts/slurm/environment_holdout.sbatch
```

Submit from the repository root. No interactive GPU allocation is necessary.
The batch job requests one GPU, eight CPUs, 64 GB RAM, and up to seven days.
The request is a time limit, not a runtime estimate. An unavailable allocation
or partition limit may require changing the request before submission.

If the dependency check fails, install the missing dependencies into the existing
environment before submitting. Do not replace a working GPU PyTorch installation
just to satisfy a CPU-package import.

## Monitor

Replace `JOBID` with the number returned by `sbatch`:

```bash
squeue -j JOBID
tail -f slurm-dt-env-holdout-JOBID.out
tail -n 60 slurm-dt-env-holdout-JOBID.err
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed
```

Training epochs are written to per-pipeline logs, not continuously to the Slurm
stdout file:

```bash
ls -t results/environment_holdout_causal_slurm/logs/*.log | head
tail -f results/environment_holdout_causal_slurm/logs/outer-building__role-outer_test__target-building00__seed-42.log
```

`MAX_TASKS=1` can be exported before submission for a remote smoke test. Unset it
before the full submission. Both runs may use the same output directory under
the same commit and source configuration. The full run skips validated outputs.

## Outputs and completion

The default source bank is `results/environment_holdout_causal_slurm/`.
After all 120 pipelines pass audit, the batch script automatically evaluates
screening and writes `results/environment_holdout_evidence/`. The latter contains
per-run measurements, development/test predictions, per-service counts, and
per-environment summaries at requested acceptance levels from 10% to 50%.

```bash
python -c "import json; p='results/environment_holdout_causal_slurm/'; a=json.load(open(p+'full_audit.json')); print('verified:',a['verified_tasks'],'/',a['expected_tasks']); print('complete:',a['complete'])"
python -c "import json; print(json.load(open('results/environment_holdout_evidence/manifest.json'))['status'])"
```

Expected final output: `verified: 120 / 120`, `complete: True`, and `complete`.
The audit files are assembled after the selected training tasks finish, so they
need not exist during the first full run. Slurm success alone is not an audit.

If training is interrupted, submit the same command again. Do not pull a new
commit or edit the training source in the middle of this bank. Configuration
checks reject a changed commit or training-source hash rather than mixing runs.
After a nonzero training exit, inspect the per-task log. A local Windows pilot
wrote valid artifacts but exited nonzero during shutdown; resume verified the
completed artifacts without retraining. The runner does not suppress such exits.

If training completes but post-processing fails, rerun just the evaluator:

```bash
python -m scripts.evaluate_environment_holdout \
  --bank results/environment_holdout_causal_slurm/merged_manifest.json
```

## Verification performed locally

The original pilot excluded all three building recordings upstream and produced
one independently replay-verified V2 trajectory. The full bank was run on
Falcon, not locally. Its imported audit records 120/120 PASS tasks, and the
screening evidence manifest reports `complete`. Only the audit and summary
artifacts are present in this local copy, so individual training-task files
cannot be rehashed or independently replayed here. Unit tests exercise all
120 splits, legacy split compatibility, rejection of invalid exclusions,
test-label isolation, and refusal of partial banks. See
`docs/revision_evidence_freeze.md` for the result and its scope.
