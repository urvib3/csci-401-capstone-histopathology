#!/bin/bash
# Recover frozen sources, resume the three dev settings, and evaluate fixed val arms.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export WCSP_ENV=${WCSP_ENV:-$PWD/.venv}
python=$WCSP_ENV/bin/python
slurm=experiments/bcss_wcsp/slurm
mkdir -p data/logs
"$python" experiments/bcss_wcsp/multiscale/frozen_runtime.py
runtime=$PWD/data/runtime/bcss_20261122/experiments/bcss_wcsp/multiscale
"$python" "$runtime/fullres_corrections.py" verify
"$python" "$runtime/fullres_followup_validation.py" freeze
dev=$(sbatch --parsable "$slurm/followup_dev_resume.sbatch");dev=${dev%%;*}
smoke=$(sbatch --parsable "$slurm/followup_smoke.sbatch");smoke=${smoke%%;*}
val=$(sbatch --parsable --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
      "$slurm/followup_validation.sbatch");val=${val%%;*}
report=$(sbatch --parsable --dependency="afterany:$dev:$smoke:$val" \
         "$slurm/followup_report.sbatch");report=${report%%;*}
"$python" - "$dev" "$smoke" "$val" "$report" <<'PY'
import json,sys
from pathlib import Path
from datetime import datetime,timezone
path=Path('data/fullres_followup_val_20261129/jobs.json')
path.write_text(json.dumps(dict(created=datetime.now(timezone.utc).isoformat(),
    cluster='discovery',dev=sys.argv[1],smoke=sys.argv[2],validation=sys.argv[3],report=sys.argv[4]),indent=2)+'\n')
PY
printf 'Dev resume: %s\nSmoke: %s\nValidation: %s\nReport/export: %s\n' "$dev" "$smoke" "$val" "$report"
