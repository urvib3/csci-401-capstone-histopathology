# BCSS: Integration and QA Handoff

## Files for Urvi

- `README.md`: full website-ready guide. Keep the relative links and headings when integrating.
- `index.html`: standalone rendered preview of the same content. It is not a deployed page.
- `BCSS_HowTo.pdf`: downloadable export of the same guide (24 pages).
- `assets/`: eight figures (pipeline, cost and block diagram, multiscale, presence, results, two before/after sets, `show` output). Copy this folder with the content.
- `smoke_check.py` and `smoke_report.json`: the four-method check and its recorded output.
- `build_exports.py`: rebuilds `index.html` and the PDF after editing `README.md`. Needs `markdown-it-py` (already in the BCSS environment) and Google Chrome or Chromium.

Pushed to `main` on 6 December 2026 (commits `1114f22` and `f631c21`); not yet integrated into the website. The guide makes no live-site claim.

## Checks for Aakanksha

1. In a clean clone with Git LFS, follow guide section 2. Expected: `verify_bcss_saved.py` passes; `smoke_check.py` prints `"passed": true` with 185 inputs verified; `pytest tests -q` prints `121 passed`.
2. On a Mac, confirm the Python is arm64 before installing (guide section 9, first row).
3. If dataset access is in scope, follow guide section 4 with four tiles. Route A needs the 8.3 GB Kaggle download, which was **not** repeated for this guide.
4. Review the QA-01 fix below. The comparison that shows it is bookkeeping-only is recorded in `verification.json`.
5. Do not mark a full dev or validation replay complete on the strength of these checks.

## Verification completed for this guide

Run on 5 December 2026, macOS arm64, Python 3.12.13, in a fresh worktree of `main` at `c285a66`:

- Git LFS download of 186 files; both `SHA256SUMS` files pass.
- Clean install of `experiments/bcss_wcsp/requirements-training.txt`; `uv pip check` clean.
- `pytest tests`: 121 passed (117 passed and 4 failed before the fix).
- `QA_Handoff/verify_bcss_saved.py`: passed, 5 methods, 3,229 tiles, 45 regions.
- `smoke_check.py`: passed; all four validation methods solved on one cropped tile and passed the no-improving-move audit.
- `python -m wcsp predict`, `solve`, `summarize`, `compare` and `show` on four Route A dev tiles with the pretrained U-Net; `predict`, `solve` and `summarize` on two tiles with the published checkpoint.
- Route B (`prepare_bcss_upstream.py --limit 1`): one region, 35 tiles. Its ground truth equals the shared dev input exactly. The published checkpoint on CPU agrees with the cached GPU labels on 99.913% of that tile's pixels.
- Troubleshooting rows reproduced: the `torch` install conflict, missing `sha256sum`, unset variables, missing dataset, `solve` without `predict`, the old checkpoint path, the frozen-source refusal and the small-grid error. The other rows were read from the code.
- PDF pages rendered and inspected; HTML local links and image alt text checked.

**Not verified:** the 8.3 GB Kaggle download; Route B for the other 150 regions; U-Net training; any GPU or SLURM job; any full dev or validation experiment; `frozen_runtime.py`, which needs cluster files; Linux or Windows setup.

## QA-01: four failing instrumentation tests

**Cause.** Commit `200b643` added `tests/wcsp/test_iteration_instrumentation.py` and `wcsp/solve/instrumentation.py`, but the solver and pipeline changes those tests exercise were never committed on any branch.

**Fix.** Bookkeeping only, in six files:

| File | Change |
| --- | --- |
| `wcsp/solve/base.py` | `SolveResult` gains a `stats` dictionary |
| `wcsp/solve/icm.py` | Records sweeps, pixel updates per sweep and a stop reason (`no_changes`, `sweep_limit`, `time_limit`) |
| `wcsp/solve/toulbar2.py` | `time_limit=None` now means no limit instead of crashing; records search nodes and backtracks when the library reports them |
| `wcsp/solve/blocks.py` | Records rounds, a stop reason and per-block inner statistics |
| `wcsp/solve/chain.py` | Collects each stage's statistics |
| `wcsp/pipeline.py` | `solve` writes `shard_*.iterations.jsonl` and adds iteration totals to the run CSV |

**Evidence that results do not change.** Dev tile 0 was solved at full 512 px with the code from `main` and with the changed code. Labels (SHA256) and energies were identical for the pixel block solver, the multiscale solver with `mu = 1`, presence, and a Toulbar2 chain on a crop.

**Limits.** `HierarchySolver` and the cluster solver report no statistics, so their runs get no count columns. (`presence` passes its inner solver's statistics through.) With worker processes (`solver.workers > 1`) the block solver returns statistics but no live events. Four of the changed files are pinned by the November frozen protocols, so those runners now refuse to resume old output folders from this code; five pinned files had already changed on `main` (BC-03).

## Known issues and next steps

| Priority | Issue | Next step |
| --- | --- | --- |
| High | BC-01: the November 29 validation cohort had been inspected earlier | Keep calling it exploratory confirmation. A real test needs new regions or a split made before tuning |
| High | BC-02: the validation cache and per-tile outputs are now archived with checksums (12.4 GB in three tar files, `deliverables/handoff_20261206/`), but the archives sit in `/scratch2/rnene/handoff_20261206/` on Ryan's cluster account. **Still open** | Ryan copies the three archives to stakeholder-owned storage; then the location goes into guide section 10 and runbook section 6.2, and someone other than Ryan runs the restore steps once |
| High | Cluster allocations (`dilkina_1463`, `biyik_1165`, `jessetho_1732`) and scratch storage have no recorded end date | Confirm dates with the stakeholder and record them in guide section 10 |
| Medium | BC-03: frozen runs pin source hashes; nine pinned files differ from the November sources | Use `frozen_runtime.py` to resume old outputs; use a new output folder for new work |
| Medium | BC-04: the audit proves a local minimum only, and the region-move budget is finite | Keep the wording in guide section 5 |
| Medium | Cached probabilities are reused without checking the checkpoint | Use a fresh `WCSP_OUT` per checkpoint; later store the checkpoint hash in the cache |
| Medium | `healthy` in result files means BCSS "other" | Explained in guide section 1; renaming would touch every result file |
| Medium | `solve` on tiles with no cached probabilities writes an empty run, and `summarize` then fails with an unclear `ValueError` | Make `solve` fail early with a message naming `predict` |
| Low | The SLURM scripts hard-code accounts and some scratch paths | Replace with variables when a new owner first runs them |
| Low | The earlier central-256 results cannot be recounted from the repository | Archive their run folders if those numbers will be cited again |

QA-03 (BCSS part) is fixed: `wcsp/README.md` no longer calls the tests NumPy-only.

QA-08 is fixed (6 December 2026): the checksum summary in guide section 3 now uses `shasum -a 256 -c --quiet SHA256SUMS && echo inputs OK`, which exits 0 when every hash passes. Checked on macOS.

## Changelog entry

5 December 2026: added the BCSS developer guide with web and PDF exports, eight figures, a four-method smoke check with recorded output, and handoff notes. Fixed QA-01: solvers now record iteration counts and stop reasons, `solve` writes `shard_*.iterations.jsonl`, and Toulbar2 accepts `time_limit: null`; all 121 tests pass. Corrected the test-dependency wording in `wcsp/README.md`. No model was trained, no experiment was rerun and no published result changed.
