#!/bin/bash
#SBATCH --clusters=discovery
#SBATCH --account=dilkina_1463
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --job-name=bcss-followup-smoke
#SBATCH --output=data/logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${WCSP_ENV:-$PWD/.venv}/bin/python" -u \
  data/runtime/bcss_20261122/experiments/bcss_wcsp/multiscale/fullres_followup_validation.py smoke
