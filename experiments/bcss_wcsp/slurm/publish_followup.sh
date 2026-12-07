#!/bin/bash
# Run from an ordinary terminal after the dependent export finishes.
# Refuses publication until all 40 dev settings and all four val arms are complete.
set -euo pipefail
email=''
commit_only=0
if (($#)); then
  if (($# == 1)) && [[ $1 == --commit-only ]]; then
    commit_only=1
  elif (($# == 2)) && [[ $1 == --email && $2 =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$ ]]; then
    email=$2
  else
    echo "Usage: bash $0 [--commit-only | --email address@example.com]" >&2
    exit 2
  fi
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$PWD/data/tools:$PATH"
python=${WCSP_ENV:-$PWD/.venv}/bin/python
"$python" - <<'PY'
import hashlib,json
from pathlib import Path
import numpy as np
out=Path('experiments/bcss_wcsp/results/full512_20261129')
export=json.loads((out/'export.json').read_text())
if export['completed']!={'corrections_dev':40,'validation':4}:
    raise SystemExit('Final export has not completed; wait for the report/export job')
for name,expected in [('corrections_dev',40),('validation',4)]:
    data=json.loads((out/f'{name}.json').read_text())
    rows=data['results']
    if len(rows)!=expected or any(r['status']!='Complete' or r['samples']!=r['expected'] for r in rows):
        raise SystemExit(f'{name} is incomplete; wait for the report/export job before publishing')
data=json.loads((out/'validation.json').read_text())
protocol=json.loads((out/'validation_protocol.json').read_text())
if hashlib.sha256((out/'validation_protocol.json').read_bytes()).hexdigest()!=data['protocol_sha256']:
    raise SystemExit('Validation export does not match its frozen protocol')
if len(protocol['samples'])!=3229 or len(protocol['ignored_tiles'])!=799:
    raise SystemExit('Validation population is incomplete')
with np.load(out/'validation_confusions.npz') as arrays:
    if list(arrays['ids'])!=[r['id'] for r in protocol['samples']]:
        raise SystemExit('Exported confusion matrices do not match the frozen tile list')
    for row in data['results']:
        matrices=arrays[row['name']]
        if matrices.shape!=(3229,5,5):
            raise SystemExit('Wrong validation confusion matrix dimensions')
        confusion=matrices.sum(0)
        diagonal=np.diag(confusion)
        union=confusion.sum(0)+confusion.sum(1)-diagonal
        miou=float(np.mean(diagonal[union>0]/union[union>0]))
        if not np.isclose(miou,row['metrics']['mIoU'],atol=1e-12,rtol=0):
            raise SystemExit('Published mIoU does not reproduce from per-tile matrices')
weights=Path('models/bcss_fullres_unet/best.pt')
with weights.open('rb') as stream:
    actual=hashlib.file_digest(stream,'sha256').hexdigest()
if actual!='9cceca988b77f0b08b276a7dac0d8ee83e9574e922fe93bfdddb8d6759fd8e17':
    raise SystemExit('Selected checkpoint is missing or has a different checksum')
PY
git lfs version
git lfs install --local
git diff --check
if ! git diff --cached --quiet; then
  echo 'Existing staged changes need review before this scoped publication.' >&2
  exit 1
fi
git add deliverables/deliverable_7.md deliverables/bcss_full512_details.md \
  deliverables/handoff_20261206 create_handoff_20261206.sh \
  experiments/bcss_wcsp/README.md experiments/bcss_wcsp/results/full512_20261129 \
  experiments/bcss_wcsp/multiscale/frozen_runtime.py \
  experiments/bcss_wcsp/multiscale/fullres_followup_validation.py \
  experiments/bcss_wcsp/multiscale/export_followup.py \
  experiments/bcss_wcsp/slurm/followup_dev_resume.sbatch \
  experiments/bcss_wcsp/slurm/followup_smoke.sbatch \
  experiments/bcss_wcsp/slurm/followup_validation.sbatch \
  experiments/bcss_wcsp/slurm/followup_report.sbatch \
  experiments/bcss_wcsp/slurm/submit_followup.sh \
  experiments/bcss_wcsp/slurm/publish_followup.sh \
  tests/test_bcss_followup_validation.py \
  models/bcss_fullres_unet/README.md models/bcss_fullres_unet/SHA256SUMS \
  models/bcss_fullres_unet/best.pt models/bcss_fullres_unet/settings.json \
  models/bcss_fullres_unet/log.csv
git diff --cached --stat
if ! git diff --cached --quiet; then
  git commit -m "Complete Deliverable 7 BCSS evidence, checkpoint, and handoff checksums"
fi
if ((commit_only)); then
  git log -1 --oneline
  exit 0
fi
branch=$(git symbolic-ref --quiet --short HEAD)
git lfs push origin "$branch"
git push
commit=$(git rev-parse HEAD)
remote=$(git ls-remote origin "refs/heads/$branch")
if [[ ${remote%%$'\t'*} != "$commit" ]]; then
  echo 'Remote branch verification failed; completion email was not sent.' >&2
  exit 1
fi
if [[ -n $email ]]; then
  mkdir -p data/fullres_followup_val_20261129
  if "$python" - "$email" "$commit" <<'PY'
import json,sys
from pathlib import Path
path=Path('data/fullres_followup_val_20261129/email_submitted.json')
data=json.loads(path.read_text()) if path.exists() else {}
raise SystemExit(0 if data.get('recipient')==sys.argv[1] and data.get('commit')==sys.argv[2] else 1)
PY
  then
    echo 'Completion email was already submitted for this commit.'
    exit 0
  fi
  body=data/fullres_followup_val_20261129/completion_email.txt
  "$python" - "$commit" "$branch" > "$body" <<'PY'
import json,sys
from pathlib import Path
base=Path('experiments/bcss_wcsp/results/full512_20261129')
data=json.loads((base/'validation.json').read_text())
print('The BCSS full-resolution validation runs and final report are complete, committed, and pushed.\n')
print('40/40 development settings and 4/4 full-validation arms completed.')
print('Validation: 4,028 tiles accounted for; 3,229 scored, 799 wholly ignored.\n')
print(f"Raw U-Net mIoU: {data['baseline']['mIoU']:.6f}")
for row in data['results']:
 print(f"{row['name']}: {row['metrics']['mIoU']:.6f}")
print('\nThese are fixed-choice follow-ups on a previously inspected validation cohort.')
print('The report includes matched-control ROI-paired intervals, per-class IoU, actual iteration counts, CSV and slide-ready charts. The selected model checkpoint and training metadata are included; weights use Git LFS.\n')
print('Commit: '+sys.argv[1])
print('https://github.com/urvib3/csci-401-capstone-histopathology/commit/'+sys.argv[1])
print('Report: https://github.com/urvib3/csci-401-capstone-histopathology/blob/'+sys.argv[2]+'/experiments/bcss_wcsp/results/full512_20261129/README.md')
PY
  notification_method=mail
  notification_job=''
  if command -v sbatch > /dev/null; then
    notification_job=$(sbatch --parsable --clusters=discovery --account=dilkina_1463 \
      --partition=main --cpus-per-task=1 --mem=128M --time=00:01:00 --chdir=/tmp \
      --job-name="bcss-report-pushed-${commit:0:8}" --mail-type=END --mail-user="$email" \
      --output=/dev/null --wrap=/bin/true)
    notification_job=${notification_job%%;*}
    notification_method=slurm_end_notification
  else
    mail -s 'BCSS full validation complete: report committed and pushed' "$email" < "$body"
  fi
  "$python" - "$email" "$commit" "$notification_method" "$notification_job" <<'PY'
import json,sys
from datetime import datetime,timezone
from pathlib import Path
Path('data/fullres_followup_val_20261129/email_submitted.json').write_text(json.dumps(dict(
    submitted_at=datetime.now(timezone.utc).isoformat(),recipient=sys.argv[1],commit=sys.argv[2],
    method=sys.argv[3],notification_job=sys.argv[4]),indent=2)+'\n')
PY
  printf 'Completion notification submitted to %s via %s (job %s)\n' "$email" "$notification_method" "$notification_job"
fi
