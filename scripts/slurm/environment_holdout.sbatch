#!/usr/bin/env bash
#SBATCH --job-name=dt-env-holdout
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-}}"
cd "${REPO_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_DIR}/public_datasets/im2nav}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/results/environment_holdout_causal_slurm}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
"${PYTHON_BIN}" -c "import numpy,pandas,scipy,sklearn,torch; from scripts import evaluate_environment_holdout; print('Training and evaluation dependencies: OK')"
"${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
test -d "${DATASET_ROOT}"
test -f "${REPO_DIR}/results/i2nav_v1_frozen/FROZEN_MANIFEST.json"
echo "Commit: $(git rev-parse HEAD)"
echo "Dataset: ${DATASET_ROOT}"
echo "Output: ${OUTPUT_DIR}"
ARGS=(--dataset-root "${DATASET_ROOT}" --output-dir "${OUTPUT_DIR}" --device cuda
      --num-workers "${SLURM_CPUS_PER_TASK:-4}" --allow-dirty)
if [[ -n "${MAX_TASKS:-}" ]]; then ARGS+=(--max-tasks "${MAX_TASKS}"); fi
srun --cpu-bind=none "${PYTHON_BIN}" -m DigitalTwin.analysis.run_environment_holdout "${ARGS[@]}"
if "${PYTHON_BIN}" -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if m.get('status')=='complete' else 1)" \
    "${OUTPUT_DIR}/merged_manifest.json"; then
    "${PYTHON_BIN}" -m scripts.evaluate_environment_holdout --bank "${OUTPUT_DIR}/merged_manifest.json"
fi
