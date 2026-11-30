#!/bin/bash
# Interleave four fixed arms over 256 shards each. Up to 512 single-thread workers.
#SBATCH --clusters=discovery
#SBATCH --account=dilkina_1463
#SBATCH --partition=main
#SBATCH --array=0-127%64
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --job-name=bcss-followup-val
#SBATCH --output=data/logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runtime=$PWD/data/runtime/bcss_20261122
root=$PWD/data/fullres_followup_val_20261129
[[ -f "$root/smoke_passed.json" ]]
python=${WCSP_ENV:-$PWD/.venv}/bin/python
treatment=$((SLURM_ARRAY_TASK_ID % 4))
group=$((SLURM_ARRAY_TASK_ID / 4))
pids=()
for ((i=0; i<8; i++)); do
  shard=$((group * 8 + i))
  "$python" -u "$runtime/experiments/bcss_wcsp/multiscale/fullres_followup_validation.py" solve \
    --root "$root" --treatment "$treatment" --shard "$shard" --shards 256 \
    > "data/logs/bcss-followup-val_${SLURM_ARRAY_JOB_ID}_${treatment}_${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
