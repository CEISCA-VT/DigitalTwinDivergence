#!/usr/bin/env bash
#SBATCH --job-name=dt-euroc-loso
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "${REPO_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PREPARED_DIR="${PREPARED_DIR:-${REPO_DIR}/results/euroc_prepared_aligned}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/results/euroc_loso_slurm}"
EVIDENCE_DIR="${EVIDENCE_DIR:-${REPO_DIR}/results/euroc_evidence_slurm}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
"${PYTHON_BIN}" -c "import cv2,yaml,numpy,pandas,scipy,torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
echo "Commit: $(git rev-parse HEAD)"
ARGS=(--prepared "${PREPARED_DIR}" --output "${OUTPUT_DIR}" --device cuda --cpu-threads 4)
if [[ "${SMOKE:-0}" == "1" ]]; then ARGS+=(--smoke); fi
srun --cpu-bind=none "${PYTHON_BIN}" -m DigitalTwin.analysis.euroc_train "${ARGS[@]}"
if "${PYTHON_BIN}" -c "import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a.get('complete') is True else 1)" \
    "${OUTPUT_DIR}/full_audit.json"; then
    if [[ -e "${EVIDENCE_DIR}" ]]; then
        echo "Evidence output already exists; verify it or choose a fresh EVIDENCE_DIR."
    else
        "${PYTHON_BIN}" -m DigitalTwin.analysis.euroc_evaluate \
            --bank "${OUTPUT_DIR}" --prepared "${PREPARED_DIR}" --output "${EVIDENCE_DIR}"
    fi
else
    echo "Partial smoke bank: full evaluation was not run."
fi
