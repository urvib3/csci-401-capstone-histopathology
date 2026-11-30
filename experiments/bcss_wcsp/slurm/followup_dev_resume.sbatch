#!/bin/bash
# Only the three settings blocked by source changes; preserve every completed tile.
#SBATCH --clusters=discovery
#SBATCH --account=dilkina_1463
#SBATCH --partition=main
#SBATCH --array=148-159%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --job-name=bcss-dev-resume
#SBATCH --output=data/logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runtime=$PWD/data/runtime/bcss_20261122
python=${WCSP_ENV:-$PWD/.venv}/bin/python
treatment=$((SLURM_ARRAY_TASK_ID / 4))
group=$((SLURM_ARRAY_TASK_ID % 4))
pids=()
for ((i=0; i<8; i++)); do
  shard=$((group * 8 + i))
  "$python" -u "$runtime/experiments/bcss_wcsp/multiscale/fullres_corrections.py" solve \
    --root "$PWD/data/fullres_corrections_20261122" --treatment "$treatment" \
    --shard "$shard" --shards 32 \
    > "data/logs/bcss-dev-resume_${SLURM_ARRAY_JOB_ID}_${treatment}_${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
