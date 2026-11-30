#!/bin/bash
#SBATCH --clusters=discovery
#SBATCH --account=dilkina_1463
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=2:00:00
#SBATCH --job-name=bcss-followup-report
#SBATCH --output=data/logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=$PWD/data/matplotlib
python=${WCSP_ENV:-$PWD/.venv}/bin/python
runtime=$PWD/data/runtime/bcss_20261122/experiments/bcss_wcsp/multiscale
"$python" -u "$runtime/fullres_corrections.py" verify
if "$python" - <<'PY'
import json
from pathlib import Path
root=Path('data/fullres_corrections_20261122')
path=root/'summary.json'
data=json.loads(path.read_text()) if path.exists() else {}
rows=data.get('results',[])
protocol=json.loads((root/'protocol.json').read_text())
complete=(len(rows)==40 and {r['name'] for r in rows}=={r['name'] for r in protocol['treatments']}
          and all(r['status']=='Complete' and r['samples']==r['expected']==185 for r in rows))
raise SystemExit(0 if complete else 1)
PY
then
  echo 'Reusing the already verified complete 40-setting dev summary.'
else
  "$python" -u "$runtime/fullres_corrections.py" report
fi
"$python" -u "$runtime/fullres_followup_validation.py" report
"$python" -u experiments/bcss_wcsp/multiscale/export_followup.py
