# Operations Runbook

**Scope:** how to keep histo-wcsp running and recoverable: environments, health checks, logs, common failures, backup/restore, recovery and access/expiry. For what the components are, see the [architecture reference](README.md). For running each study, see the [PanNuke guide](../PanNuke/README.md) and the BCSS guide.

**Owner:** Abhishek Kakolla · **Reviewed against:** `main` at `c285a66` (5 December 2026) · [PDF](Operations_Runbook.pdf) · [HTML](runbook.html)

## 1. What is being operated

| Component | Operated? | Notes |
| --- | --- | --- |
| GitHub repository `urvib3/csci-401-capstone-histopathology` | Yes | Source, configs, saved results, docs. Public. |
| Git LFS objects | Yes | BCSS checkpoint and 185 frozen dev inputs (~650 MB total). |
| GitHub Pages site (`docs/`) | Yes | Static HTML. No build step for the current D7 page. |
| Local / CARC compute | Yes, when re-running | Laptops (CPU / Apple MPS) and USC CARC Discovery (SLURM). Nothing runs continuously. |
| Application server, database, API keys, live inference service | **N/A** | None exist. There is nothing to monitor for uptime, migrate or rotate. Reassess only if a hosted service is added. |

Because nothing runs continuously, "operations" here means four things: rebuilding an environment, re-running or resuming jobs, restoring artifacts, and handing over access.

## 2. Environments

Use separate virtual environments. The pipelines pin different TIAToolbox versions.

| Environment | Create | Use for |
| --- | --- | --- |
| **Base** | `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pandas pyyaml scipy` | Tests, solving from cached probabilities, summaries, saved-result checks |
| **BCSS pinned** | `python3.12 -m venv ../bcss-env && ../bcss-env/bin/pip install -r experiments/bcss_wcsp/requirements-training.txt` | BCSS inference/training (torch 2.5.1, torchvision 0.20.1, tiatoolbox 2.1.3) |
| **PanNuke** | Python **3.12** at exactly `.venv/` with `tiatoolbox==2.1.2` and extras (see PanNuke guide section 3) | HoVer-Net inference. The legacy loader reads TIAToolbox files at `.venv/lib/python3.12/site-packages/tiatoolbox/`. |
| **CARC** | `module load gcc/13.3.0 python/3.11.9`, then a venv at `/scratch1/$USER/envs/wcsp` (or set `$WCSP_ENV`) | SLURM jobs; scripts activate `$WCSP_ENV` themselves |

Run `pip check` after every install. The QA pack recorded fresh installs taking about 3 minutes each on macOS ARM64.

## 3. Routine health check

Run these from the repository root after cloning, after a dependency change, and before a release. None of them downloads datasets or reruns experiments.

```sh
git lfs install && git lfs pull
(cd models/bcss_fullres_unet && shasum -a 256 -c SHA256SUMS)
(cd data/fullres_multiscale_20261115 && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -m pytest tests -q
.venv/bin/python Project_Docs_D7/PanNuke/smoke_check.py
.venv/bin/python Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .
.venv/bin/python -m wcsp --help
```

On Linux, use `sha256sum -c` in place of `shasum -a 256 -c`.

**Expected today (6 December 2026):** both checksum files OK, pytest **117 passed, 4 failed** (the known QA-01 tests, section 9), PanNuke smoke `"passed": true`, BCSS recount passes, and `--help` lists the seven commands. Anything else is a regression; check section 5.

## 4. Logs and where to look

| Source | Location | What it contains |
| --- | --- | --- |
| `python -m wcsp predict/solve` stdout | Terminal, or the SLURM log | One line per sample: `i/n id: E before -> after, changed x%, seconds`; predict prints seconds per sample |
| SLURM logs, older wrappers (`wcsp`, `sweep`, `tonight_*`) | `/scratch1/$USER/wcsp_logs/<job-name>_<arrayjob>_<task>.out` | stdout + stderr per array task |
| SLURM logs, newer wrappers (`fullres_*`, `corrections_*`, `followup_*`, `train*`) | `data/logs/<job-name>_<job>[_<task>].out` relative to the submit directory | Same, kept inside the (ignored) `data/` tree |
| Run directory | `$WCSP_OUT/runs/<run>/<split>/` | `config.json` (exact resolved config), `shard_*.csv` (per-sample energies, seconds, changed fraction), `trace_*.jsonl` (per-step solver trace where available) |
| Full-res studies | `data/fullres_*/` | Per-tile iteration logs for unfinished tiles; `jobs.json` records the submitted job IDs |
| PanNuke stages | `experiments/pannuke_wcsp/organ_wcsp/<organ>/{infer,dev,test}.log` | Stage output kept with the archive |
| QA evidence | `Project_Docs_D7/QA_Handoff/evidence/<date>/` | Command, timing, exit status and full log of every QA check |

Useful SLURM commands on CARC:

```sh
squeue -u $USER                                  # what is queued/running
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
grep -l -E "Error|Traceback|CANCELLED|OUT_OF_MEMORY" /scratch1/$USER/wcsp_logs/*.out
ls $WCSP_OUT/runs/<run>/<split>/shard_*_of_0020.npz | wc -l   # should equal the shard count
```

## 5. Common failures

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `_pickle.UnpicklingError` / `invalid load key, 'v'` loading `best.pt`, or `np.load` fails on an `inputs/*.npz` | File is still a Git LFS **pointer** (starts with `version https://git-lfs...`) | `git lfs install && git lfs pull --include="<path>" --exclude=""`, then verify `SHA256SUMS` |
| `KeyError`/`FileNotFoundError` on `$WCSP_DATA/...` or a literal `$WCSP_OUT` folder appears | Environment variable not set, so `expandvars` left it unexpanded | `export WCSP_DATA=$PWD/data WCSP_OUT=$PWD/data/outputs` (or the scratch paths) |
| `.../shard_0003_of_0020.npz exists; skipping.` | Shard already done; this is intended | Delete that shard's `.npz` and `.csv` to recompute, or use a new `--run` name |
| `solve` processes 0 samples | No probability cache for that split and classifier (or `cache_tag`); `solve` only visits samples found in the cache | Run `predict` for the same `--split` and classifier first; check `$WCSP_OUT/cache/<dataset>/<classifier>/<split>/` |
| `ValueError: unknown problem settings` | Typo or unsupported key in YAML / `--set` | Check the field names of `ProblemConfig` in `wcsp/config.py` |
| `ModuleNotFoundError: pandas` / `yaml` when running tests | Base requirements only | Install `pandas pyyaml scipy` (QA-03) |
| `TypeError` at `np.ceil(self.time_limit)` in `toulbar2.py` | `time_limit: null` is not supported yet (QA-01) | Give a numeric `time_limit` |
| `AttributeError: 'SolveResult' object has no attribute 'stats'` | Instrumentation contract not implemented (QA-01) | Known; see section 9 |
| Frozen runner exits with `Frozen fit artifact changed` / `Cannot recover exact frozen source` / hash mismatch | Checkout differs from the frozen protocol | Do **not** edit the protocol. Rebuild the runtime copy (section 7.3) |
| SLURM `TIMEOUT` on full-res arrays | Unconverged tile hit the 12 h wall limit | Resubmit the same array. Completed tiles are reused; the interrupted tile restarts from its initial labels and stays marked incomplete until it finishes |
| SLURM `OUT_OF_MEMORY` | Large whole-tile or hierarchy solves | Resubmit with more memory (`sbatch --mem=64G ...`) or fewer CPUs per task |
| `Invalid account or account/partition combination` | Your CARC user is not on the account hard-coded in the script | Override: `sbatch --account=<your_account> --partition=main ...` (section 8) |
| PanNuke inference fails reading TIAToolbox sources or hashes differ | Wrong Python version / venv location / TIAToolbox version | Recreate `.venv` with Python 3.12 and `tiatoolbox==2.1.2` exactly where the guide says |
| `FileNotFoundError ... pannuke_d5/cache/tp_2324.npz` in D5 unit tests | Legacy cache not in Git (QA-02) | Treat as a cache-dependent integration test; rebuild via the D5 README or skip that test explicitly |
| `--gpu` does nothing on an NVIDIA machine (PanNuke) | That flag selects Apple MPS only | Omit it on CPU; CUDA is not wired in for PanNuke |
| Kaggle download stops partway | Network interruption | Re-run `scripts/download_bcss.py`; it resumes with an HTTP Range request |
| Stray `*.partial.npz` / `*.tmp` files | A job was killed mid-write | Delete them; the next run rewrites the real file atomically |

## 6. Backup and restore

![Storage tiers and how each comes back](assets/storage_tiers.svg)

### 6.1 What is backed up, and where

| Tier | Contents | Backup | Retention / expiry |
| --- | --- | --- | --- |
| Git on GitHub | All code, configs, scripts, saved results, figures, docs | Every clone is a full copy. GitHub hosts the canonical one. | Indefinite while the repository exists. No expiry documented. |
| Git LFS on GitHub | `models/bcss_fullres_unet/best.pt`, `data/fullres_multiscale_20261115/inputs/*.npz` | GitHub LFS storage, plus any machine that ran `git lfs pull` | Tied to the repository owner's LFS storage/bandwidth quota. If the quota runs out, downloads fail until it resets or more is bought. |
| Public upstream | BCSS (Kaggle CC0; HistomicsTK demo server), PanNuke folds (Warwick TIA), TIAToolbox/Hugging Face weights | Not ours; restored by download | **Not under our control.** URLs can change. Keep one local copy of each archive you rely on, with its SHA256. |
| Local / scratch only | Probability caches, run directories, `data/outputs`, `data/runtime`, SLURM logs, PanNuke `cache/` folders | **None** | Lost with the machine. CARC `/scratch1` is not backed up and may be purged by CARC policy. |

**Policy:** anything a result depends on must be either in Git/LFS, downloadable from a public source with a recorded checksum, or regenerable from those two by a documented command. All archived results meet this rule, with two exceptions: the BCSS validation probability caches and the Colon archive (below).

### 6.2 Restore procedures

**Full repository (new machine or new maintainer):**

```sh
git clone https://github.com/urvib3/csci-401-capstone-histopathology.git
cd csci-401-capstone-histopathology
git lfs install && git lfs pull
(cd models/bcss_fullres_unet && shasum -a 256 -c SHA256SUMS)
(cd data/fullres_multiscale_20261115 && shasum -a 256 -c SHA256SUMS)
```

Then run the section 3 health check.

**BCSS dataset:** `python3 scripts/download_bcss.py` (Kaggle release), or `python3 scripts/prepare_bcss_upstream.py` for preparation v2 (writes `data/bcss/manifest.json`; resumes per ROI; errors go to `data/bcss/download_errors.json`). Training must wait until all 151 ROIs are present.

**PanNuke data and checkpoint:** follow PanNuke guide section 3. Verify the checkpoint SHA256 `789b2be8bdaf532627f584a009f83b3ba06e04c0e55c1635252ff12785ef57e8` before loading it.

**Experiment paths that expect the checkpoint elsewhere:** `mkdir -p data/outputs/tonight/full512 && cp models/bcss_fullres_unet/best.pt data/outputs/tonight/full512/best.pt`, or pass `--set classifier.checkpoint=models/bcss_fullres_unet/best.pt`.

**Probability caches and runs:** regenerate with `python -m wcsp predict`, then `solve` (or the PanNuke `infer` stage). Outputs are deterministic for a given checkpoint, data and config. Floating-point differences across hardware can move individual pixels.

**BCSS validation caches (gap):** the November 29 validation replay needs probability maps that are not in the repository. They are identified by the hashes in `experiments/bcss_wcsp/results/full512_20261129/validation_protocol.json`. Until Ryan publishes a durable storage link, the restore route is: regenerate the full-resolution U-Net predictions on val, then check that their hashes match the protocol. If they don't match, the replay is a new run, not a reproduction. The saved metrics themselves can always be recounted with `verify_bcss_saved.py`.

**Colon archive:** fetch branch `organ-wcsp-colon` (commit `1ac322c`) until PR #3 is merged.

### 6.3 Restore check

A restore counts as successful only when the section 3 health check passes on the restored copy. Record the date, commit and who ran it in the [handoff checklist](../QA_Handoff/HANDOFF_CHECKLIST.md).

## 7. Recovery procedures

### 7.1 Interrupted or failed SLURM arrays (`wcsp.sbatch`, `sweep.sbatch`)

1. Find which tasks failed: `sacct -j <jobid> --format=JobID,State,ExitCode`.
2. Read their logs (section 4). Fix the cause if it is not a timeout or a node failure.
3. Delete any `*.partial.npz` in the cache dir.
4. Resubmit the **same command with the same `--shards`**. Finished shards print `exists; skipping.`, and only missing shards are computed. You can limit the array to the failed indices, e.g. `--array=3,7,12`.
5. Check that the shard count is complete, then run `summarize`.

Never mix shard counts in one run directory (e.g. `_of_0010` and `_of_0020`). `summarize` would count those samples twice. Use a new `--run` name instead.

### 7.2 Corrupted or suspicious output

If a summary looks wrong, open `config.json` in the run directory first. It is the exact configuration that produced the run. To recompute, move the run directory aside (don't delete it until the new run is checked) and re-run `solve` + `summarize`.

### 7.3 Frozen BCSS full-resolution runs (BC-03)

The full-resolution studies are pinned to exact source files by SHA256 in `data/fullres_corrections_20261122/protocol.json` and the follow-up `validation_protocol.json`. Editing a pinned source in the checkout while jobs ran once broke runs. Recovery **never** edits the checkout or the protocol:

```sh
python experiments/bcss_wcsp/multiscale/frozen_runtime.py
runtime=data/runtime/bcss_20261122/experiments/bcss_wcsp/multiscale
python $runtime/fullres_corrections.py verify
```

`frozen_runtime.py` rebuilds every pinned file into `data/runtime/bcss_20261122/`. It takes each file from the checkout if its hash still matches, and otherwise from Git commit `476d1b9`. It refuses to overwrite a runtime file with different contents, and it symlinks `data/` back to the checkout. The `submit_*.sh` scripts call it before submitting, so jobs run the frozen copy. If `git show` fails because commit `476d1b9` is missing from your clone, run `git fetch origin` and retry. If it then reports `Cannot recover exact frozen source`, neither the checkout nor that commit has the pinned bytes: stop, and ask the BCSS owner instead of editing hashes. If it reports `Refusing to replace an existing runtime source`, move the old `data/runtime/bcss_20261122` aside and rebuild.

### 7.4 PanNuke archived study

The archived organ folders already contain frozen and tested results. **Do not run their `dev`/`test` stages in place**: the stage guards stop with `frozen.json already exists: do not retune.` or `evaluation.json exists: the test split is scored once.`, and deleting those files to get past them destroys evidence. Use the same-depth replay folder recipe in PanNuke guide section 4.

### 7.5 Website

GitHub Pages serves `/docs` from `main` (checked with the GitHub API on 6 December 2026). To roll back a bad site change, revert the commit that changed `docs/` (`git revert <sha>`) and push. Pages redeploys within minutes. Keep `docs/deliverable7/` unchanged when adding the new handoff site (Urvi owns deployment/rollback for `docs/site/`).

## 8. Access, expiry and credential rotation

No passwords, tokens or keys are stored in this repository, and none should be. The table lists what a new maintainer needs and who controls it.

| Resource | Access needed | Controlled by | Expiry / rotation | Handoff action |
| --- | --- | --- | --- | --- |
| GitHub repository | Read: public. Write: collaborator. Admin: owner. | Repository owner (`urvib3`) | None documented. Personal access tokens / SSH keys belong to each person and expire on their own settings. | Owner adds the stakeholder as admin (or transfers the repo) and records the date in the handoff checklist. Departing members are removed as collaborators. |
| Git LFS | Same as repository; push needs write access | Repository owner's GitHub plan | Quota-based, not time-based | Owner confirms LFS quota covers ~650 MB plus downloads, or moves the objects to the stakeholder's account on transfer |
| GitHub Pages | Pages settings: admin | Repository owner | None | Comes with repository admin; see section 7.5 |
| USC CARC Discovery | CARC account on a project allocation | Allocation PIs | Allocations renew on CARC's schedule; student accounts end with USC status | Scripts hard-code `biyik_1165`, `dilkina_1463` and `jessetho_1732`. A new user overrides with `sbatch --account=...`. Continued use needs the stakeholder's own allocation. `/scratch1` data is not transferred. |
| Kaggle BCSS, HistomicsTK, Warwick PanNuke, Hugging Face | Anonymous public download | Upstream hosts | Outside our control | Keep local archive copies + checksums (section 6.1) |
| Application API keys, database, hosted inference | **N/A** | — | — | Nothing to rotate. If one is added later, store secrets outside Git (environment variables or a secrets manager) and add a rotation row here. |

**If a credential is ever committed by mistake:** revoke it at the issuer first, then remove it from history. Assume it was already copied, because the repository is public.

**Account recovery and 2FA** for GitHub belong to each account holder and must not be written here. The handoff checklist records only that they were verified, by whom and when.

## 9. Known issues for maintainers

| ID | Issue | Status / recommended action |
| --- | --- | --- |
| **QA-01** | 4 tests in `tests/wcsp/test_iteration_instrumentation.py` fail. **Diagnosis:** the tests and the helper `wcsp/solve/instrumentation.py` (`capture_events`, `emit`, `iteration_totals`) were committed on 2 Nov 2026 (`200b643`), but the solvers were never wired to them. `SolveResult` has no `stats` field, ICM/blocks/chain never call `emit`, `Toulbar2Solver` does `np.ceil(None)` when `time_limit` is null, and `pipeline.solve` never writes `*.iterations.jsonl`. No archived result depends on it: the November results recorded iteration counts with their own runners. | Owner: Ryan (solver maintainer), agreed with Abhishek. Recommended: implement the contract (add `stats: dict` to `SolveResult`, fill it in ICM/blocks/chain/toulbar2, map `time_limit: None` to no limit, and write the events file in `pipeline.solve`) rather than deleting the tests. Until then, report the suite as "117 pass, 4 known failures". |
| QA-02 | D5 test needs an uncommitted cache | Kashvi; see section 5 |
| QA-03 | Base requirements lack test deps; `wcsp/README.md` says tests are NumPy-only | Install `pandas pyyaml scipy`; wording fix pending with the BCSS owner |
| BC-02 | BCSS validation caches not published | Ryan; section 6.2 |
| BC-03 | Frozen runs depend on exact historical sources | Handled by section 7.3; never weaken the hash checks |
| PN-01 | PanNuke inference needs Python 3.12 at `.venv` with exact TIAToolbox paths | Kashvi; see section 2 |

The full register with priorities is in [KNOWN_ISSUES_ROADMAP.md](../QA_Handoff/KNOWN_ISSUES_ROADMAP.md).

## 10. Maintenance checklist

**Before changing shared code (`wcsp/`, `benchmarks/bcss/loader/`):** run the full test suite. Check that the file is not pinned by a frozen protocol (`grep -r "<path>" data/fullres_*/protocol.json experiments/bcss_wcsp/results/*/*protocol*.json`). If it is pinned, the change is still allowed, because frozen runs use the runtime copy, but say so in the commit message.

**Before a release/tag:** health check (section 3) on a fresh clone, LFS checksums, link check of the docs, and an updated changelog. The release owner records the tag and commit in the handoff checklist.

**After a member leaves:** remove repository write access, and move anything they kept only on scratch or a laptop into Git/LFS or a documented download.
