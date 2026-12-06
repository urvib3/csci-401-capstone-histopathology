# Independent Deliverable 7 QA report

**Reviewer:** Aakanksha Peeru  
**Date:** 5 December 2026, America/Los_Angeles  
**Reviewed main commit:** `f71f4fe3cc49173c233ca43e3586dd50b47f9400`  
**Disposition:** Available checks completed; final sign-off remains pending.

The published PanNuke and BCSS saved scores can be independently recounted. Fresh setup and command-help checks succeed. The shared test suite has four reproducible failures in both environments, and one legacy PanNuke test needs an unavailable cache. Missing owner deliverables, authenticated access and final release/submission checks remain explicit dependencies, not completed work.

## Check results

| Check | Observed result | Evidence |
| --- | --- | --- |
| PanNuke fresh Python 3.12 setup | PASS; documented pip alternative installed; dependency consistency check passed | [Install](evidence/2026-12-05/04_pannuke_full_install.log), [pip check](evidence/2026-12-05/09_pip_check.log) |
| PanNuke saved-result smoke | PASS; 23 method scores, eight frozen configurations, fit-only prior IDs, split isolation/source hashes and three winner intervals | [Output](evidence/2026-12-05/03_pannuke_saved.log) |
| PanNuke wrapper `--help` | PASS; no experiment stage invoked | [Output](evidence/2026-12-05/07_pannuke_help.log) |
| PanNuke installed architecture and TP labels | PASS; both official source hashes match the saved receipt; IDs 0–5 checked against package metadata | [Environment and mapping](evidence/2026-12-05/20_pannuke_environment_final.log) |
| PanNuke D5 legacy unit tests | **12 pass, one error**; `test_real_outputs` needs missing `tp_2324.npz`. Some other methods conditionally bypass absent cached inputs | [Output](evidence/2026-12-05/11_pannuke_pixel_tests.log) |
| PanNuke hierarchy and scaling tests | PASS; five hierarchy tests and two scaling tests | [Hierarchy](evidence/2026-12-05/12_pannuke_hierarchy_tests.log), [scaling](evidence/2026-12-05/13_pannuke_scaling_tests.log) |
| BCSS fresh pinned training requirements | PASS; separate environment with Torch 2.5.1, torchvision 0.20.1 and TIAToolbox 2.1.3; dependency consistency passed | [Install](evidence/2026-12-05/17_bcss_install.log), [environment](evidence/2026-12-05/21_bcss_environment.log), [pip check](evidence/2026-12-05/19_bcss_pip_check.log) |
| BCSS saved metrics and intervals | PASS; independently recounted five methods, 3,229 scored tiles, 45 ROI groups and eight reported comparisons | [Output](evidence/2026-12-05/05b_bcss_saved.log) |
| BCSS CLI `--help` in pinned environment | PASS; no training, prediction or solve command invoked | [Output](evidence/2026-12-05/23_bcss_pinned_help.log) |
| BCSS checkpoint | PASS; actual 147,627,952-byte Git LFS payload matches the published SHA256 | [Input inventory](evidence/2026-12-05/00_environment_and_inputs.json) |
| Existing repository tests, PanNuke environment | **117 pass, four fail, no skips** | [Full log](evidence/2026-12-05/08_existing_tests.log) |
| Existing repository tests, BCSS pinned environment | **117 pass, the same four fail, no skips** | [Full log](evidence/2026-12-05/18_bcss_pinned_tests.log) |
| Available guide/model/result local links | PASS; 69 relative targets resolve on disk | [Link inventory](evidence/2026-12-05/06b_links_and_public_access.json) |
| PanNuke PDF export | All 13 pages rendered and visually inspected; no visible clipping, overlapping tables, missing diagrams or blank pages | [Review record](evidence/2026-12-05/15_pdf_review.json) |
| Public repo, Pages root/legacy D7, PanNuke downloads | Five endpoints returned HTTP 200 to anonymous HEAD; no tags/releases listed by public API at review | [Access record](evidence/2026-12-05/06b_links_and_public_access.json) |
| Original Colon archive, separate from reviewed main | Located clean branch `organ-wcsp-colon` at `1ac322c`; checked 14 files, split/config/source hash chain, 252 dev rows and 2,756 patch-method rows | [Inventory](evidence/2026-12-05/22_colon_archive_inventory.log) |

The two 117-pass runs exercise the same tests in two environments; they are not 234 distinct tests. The local link check verifies target existence, not every anchor or remote URL. Public reachability does not establish stakeholder permissions, video playback or final website readiness.

## What was independently verified in the results

**PanNuke:** the owner's read-only smoke checker was run from a clean checkout. It reproduced the Breast split (168 fit / 84 dev / 169 test), 1,235 exclusions, 23 saved method scores and the three winner intervals using 5,000 paired patch resamples. Raw TP biological mIoU is **0.4323484191**, fixed-mask voting **0.4343741027**, and Breast type-set WCSP **0.4484410356**. The gain over raw TP is **0.0160926165**. This repeats arithmetic from saved confusions; it does not rerun HoVer-Net or certify the original inference.

**BCSS:** the new [independent verifier](verify_bcss_saved.py) uses NumPy and its own metric/bootstrap implementation, without importing the original solver or metric functions. It verifies the protocol hash, sample IDs/order, scored/ignored disjointness, identical ground-truth marginals, pixel totals, unchanged development-selected settings, pooled per-class metrics and 2,000 paired ROI-bootstrap resamples with seed 0. The 799 ignored tiles are excluded as specified in the archived protocol.

| Saved BCSS method | Recounted mIoU |
| --- | ---: |
| Raw U-Net | 0.6706648280 |
| Pixel control (`temp1_mu0`) | 0.6724139508 |
| Multiscale control (`temp1_mu1`) | 0.6738510713 |
| Type presence (`presence4000_mu1`) | 0.6763412945 |
| Connected-region proposals (`regions_components_mu0`) | 0.6789470597 |

Connected-region gain over raw U-Net is **0.0082822316**, with 95% ROI-bootstrap CI **[0.0038265292, 0.0122917122]**. Against its pixel control, the gain is **0.0065331089**, CI **[0.0023768748, 0.0102756025]**. These reproduce the archive; they are not new experiments or an unseen test. The reused validation-cohort caveat remains. The saved `p_not_better` quantity is reproduced as the fraction of bootstrap gains at or below zero, not relabeled as a Holm-adjusted hypothesis test.

**Colon:** only archive integrity and table consistency were checked in this pass. The 105/52/106 split, historical exclusions, eight frozen winners, development patch lists, all method-patch row combinations, means of reported per-class IoUs and hash chain match. No Colon metrics or confidence intervals were recomputed from predictions. User authorization to publish this existing archive is separate from approval for a final D7 release.

Publication completed on `organ-wcsp-colon`, remote commit `1ac322c42d31a758c6077f804b35fcca20f63a9a`, with [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3). The remote SHA and 14-file PR scope were verified; main was not changed. [Publication receipt](evidence/2026-12-05/24_colon_publication.json).

## Reproducible failures for owners

The following tests fail identically with PanNuke's TIAToolbox 2.1.2 setup and BCSS's pinned TIAToolbox 2.1.3 / Torch 2.5.1 setup:

| Test in `tests/wcsp/test_iteration_instrumentation.py` | Actual failure | Impact / proposed owner |
| --- | --- | --- |
| `test_icm_counts_distinguish_convergence_and_sweep_cap` | `SolveResult` has no `stats` attribute | Iteration/stop-reason contract unavailable; shared solver owner |
| `test_nested_stage_and_block_counts_match_streamed_events` | Same missing `stats` attribute | Nested counts cannot be verified through the tested interface; shared solver owner |
| `test_real_toulbar_counts_and_no_search_limit` | `np.ceil(self.time_limit)` receives `None` at `wcsp/solve/toulbar2.py:111` | Explicit no-time-limit configuration crashes; shared solver owner |
| `test_pipeline_persists_details_and_csv_totals` | Expected `shard_0000_of_0001.iterations.jsonl` not created | Per-sample iteration evidence unavailable through the tested output contract; pipeline owner |

Ryan and Abhishek should identify the authoritative fix owner. Guide/code owners make their fixes; this QA pack does not alter solver behavior or archived outputs. These failures do not by themselves invalidate independently recounted archived scores, but they prevent claiming a fully passing current suite or verified instrumentation.

Minimal reproduction after the documented BCSS installation:

```sh
python -m pytest tests/wcsp/test_iteration_instrumentation.py -q
```

The separate D5 error is `FileNotFoundError` for `experiments/pannuke_wcsp/pannuke_d5/cache/tp_2324.npz`. Reproduce with:

```sh
python -m unittest discover -s experiments/pannuke_wcsp/pannuke_d5 -v
```

Kashvi/Aakanksha should document the exact cache recovery route or explicitly separate cache-dependent checks from data-free tests. Do not report all real-image checks as executed when a test body conditionally bypassed missing data.

## Environment and exact commands

Review used macOS ARM64 and Python **3.12.8**. A fresh **local shared-object clone** of the fetched main commit was used, not a fresh remote download. The checkout and virtual environments were new; old probability/data caches were not copied. The user's existing Python 3.13 environment was left unchanged. Archived model/data downloads and full inference were outside this smoke-check scope.

In the clean checkout, the guide's pip alternative was executed:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python Project_Docs_D7/PanNuke/smoke_check.py
.venv/bin/python -m pip install -r requirements.txt \
  tiatoolbox==2.1.2 numba pyyaml scipy matplotlib scikit-image opencv-python-headless
.venv/bin/python -m pip check
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/breast/run_all.py --help
.venv/bin/python -m pytest tests -q -rs -p no:cacheprovider
.venv/bin/python -m unittest discover -s experiments/pannuke_wcsp/pannuke_d5 -v
.venv/bin/python -m unittest discover -s experiments/pannuke_wcsp/hierarchy_20261109 -v
.venv/bin/python -m unittest discover -s experiments/pannuke_wcsp/scaling_siblings_20261109 -v
```

BCSS was checked separately to respect its different pinned versions:

```sh
python3.12 -m venv ../bcss-env
../bcss-env/bin/python -m pip install -r experiments/bcss_wcsp/requirements-training.txt
../bcss-env/bin/python -m pip check
../bcss-env/bin/python -m wcsp --help
../bcss-env/bin/python -m pytest tests -q -rs -p no:cacheprovider
```

From a checkout containing this QA pack, use the commands below. To audit an earlier checkout, invoke these helpers by absolute path with the current directory set to that review checkout; the BCSS verifier also accepts an explicit `--repo` path.

```sh
.venv/bin/python Project_Docs_D7/QA_Handoff/environment_probe.py --pipeline pannuke
../bcss-env/bin/python Project_Docs_D7/QA_Handoff/environment_probe.py --pipeline bcss
.venv/bin/python Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .
```

The [capture helper](capture_check.py) records command, start time, wall duration, exit status and log. It sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` and `PYTHONDONTWRITEBYTECODE=1`; existing-test runs also wrote JUnit XML outside the repository. Each captured command has a bounded timeout. The adjacent JSON records are authoritative for the exact executed command and environment path. `${REPO}`, `${QA_CLONE}`, `${HOME}` and `${TMPDIR}` are redacted local-path placeholders, not literal shell commands.

Observed wall durations: PanNuke full dependency install **180.9 s**, BCSS pinned install **193.7 s**, shared test suite **75.7 s / 78.4 s**, PanNuke saved smoke **0.71 s**, BCSS saved recount **0.18 s**. They describe this machine/cache state, not a performance benchmark or inference timing.

## Evidence qualifications and remaining work

- The initial BCSS checker attempt (`05`) failed because this new QA script treated ignored IDs as dictionaries. It was corrected to match the archive schema; passing rerun `05b` is authoritative. This was a QA-script error, not a BCSS pipeline defect.
- Initial public-link checks (`06`) failed because the local system Python lacked a usable CA bundle. Repeating with system curl, with certificate verification enabled, returned HTTP 200 (`06b`). TLS verification was not disabled; these were not reported as broken site links.
- PDF rendering emitted fontconfig/cache warnings but produced all 13 pages for inspection. This does not certify screen-reader accessibility or every PDF hyperlink.
- `14` records an earlier version of the environment probe; `20` reruns the final readable probe and verifies the explicit TP ID-to-name dictionary. `21` records the pinned BCSS environment.
- No raw PanNuke checkpoint, raw dataset, fresh inference, protected test rerun, new sweep, native-library compatibility across other platforms, pixel-edit locations, archived solver trajectories or patient independence was verified.
- Final BCSS guide/export, architecture reference, runbook, integrated site/video and stakeholder access cannot be signed off until supplied. The [checklist](HANDOFF_CHECKLIST.md) gives closure evidence; the [issue register](KNOWN_ISSUES_ROADMAP.md) records owner requests.

All original experiment outputs, source files and the legacy D7 site were preserved. Final release, publication approval and stakeholder acknowledgment remain pending.
