# QA follow-up — 6 December 2026

**Owner:** Aakanksha Peeru. **Disposition:** available QA completed; final handoff remains pending external deliverables and confirmations.

**QA-01 is closed:** Ryan's solver fix passes all **121 existing tests**, with zero failures or skips. Both saved-result checkers and the new BCSS four-method smoke check pass. The original [December 5 report](QA_REPORT.md) and evidence are preserved; its four failures describe the earlier code, not current main.

## What was reviewed

- Current main: `3c8f7af954d2bdac576209a8e3d43cc77f343873` (Ryan's fix `1114f22`, BCSS guide `f631c21`, handoff note `3c8f7af`).
- Abhishek's architecture/reference and operations runbook: [`type-set-sweep` at `55a4dff`](https://github.com/urvib3/csci-401-capstone-histopathology/tree/55a4dff79f889b08e01765f0446151155e839815/Project_Docs_D7/Architecture). These documents were reviewed from a branch snapshot; they are **not merged into main**.
- A separate local source checkout and the pinned BCSS environment installed during December 5 QA were used. Python 3.12.8, macOS arm64; exact package versions are in [review context](evidence/2026-12-06/00_review_context.json). This follow-up is not a new installation or recipient restore test.
- Existing local LFS payloads were copied into the review checkout and checked against published hashes. No model inference, training, parameter sweep, full validation rerun or new protected test evaluation was performed.

## Independent checks and results

Times below are captured wall-clock times from this machine, not performance benchmarks; independent checks ran concurrently.

| Check | Result | Time / evidence |
| --- | --- | --- |
| Full existing `tests/` suite | **121 passed, 0 failed, 0 skipped**; includes the four former QA-01 failures | 53.9 s; [log](evidence/2026-12-06/01_full_tests.log) |
| BCSS guide smoke | **Pass**: four methods solve one 256 × 256 development crop; energy decreases and local no-improving-move audits pass | 80.5 s; [log](evidence/2026-12-06/02_bcss_smoke.log) |
| BCSS saved-result recount | **Pass**: five methods, 3,229 scored tiles, 45 ROIs; reported paired ROI-bootstrap comparisons reproduced | 0.25 s; [log](evidence/2026-12-06/03_bcss_saved.log) |
| PanNuke saved-result recount | **Pass**: 23 saved method scores and reported paired intervals; 168 fit / 84 dev / 169 test split | 0.27 s; [log](evidence/2026-12-06/04_pannuke_saved.log) |
| Dependency check / CLI | `pip check` passes; CLI lists all seven expected commands | [dependency log](evidence/2026-12-06/05_dependency_check.log), [CLI log](evidence/2026-12-06/06_cli_help.log) |
| Model and shared input hashes | All **189 checksum entries** pass: checkpoint/settings/log plus 185 dev inputs and protocol | [checksums](evidence/2026-12-06/07_checksums.json) |
| New guide links/assets | **85 relative references across eight Markdown/HTML documents** resolve; checked local anchors resolve | [link audit](evidence/2026-12-06/08_document_links.json) |
| New PDF exports | **40 pages** rendered and inspected: BCSS 23, architecture 10, runbook 7; no clipping/overlap/missing-content issue observed | [PDF review](evidence/2026-12-06/10_pdf_review.json) |

The BCSS smoke uses the **top-left 256 × 256 crop of development tile 0**, not a new full-patch study. It also recounts the saved 185-tile development baseline at mIoU 0.6524144074620204. Its four methods reproduce the owner's reported energies, changed pixels, accuracy and rounds; timing is machine-dependent:

| Smoke method | Changed pixels | Pixel accuracy | Solver rounds |
| --- | ---: | ---: | ---: |
| `temp1_mu0` | 577 | 0.546951 | 2 |
| `temp1_mu1` | 1,331 | 0.547104 | 5 |
| `presence4000_mu1` | 9,499 | 0.545898 | 6 |
| `regions_components_mu0` | 3,047 | 0.578720 | 4 |

These are smoke-test outputs, not new evidence that one method generalizes better. Saved-result recounts verify arithmetic and archived comparisons; they do not reproduce network execution or establish patient independence. Full inference/download checks in Ryan's own verification file remain **owner-reported**, not independently repeated here.

## Documentation findings for the owners

The source-based review found the following updates. Per the task division, the guide owners make their own revisions; QA has not edited their guides or exports. Detailed locations and closure criteria are in [document findings](evidence/2026-12-06/11_document_findings.json).

| Finding | Requested change | Owner |
| --- | --- | --- |
| **QA-07a: old test expectations** | Change current health-check expectations to 121 passing tests; close QA-01 in current status. Preserve the earlier 117/4 run as historical evidence. Refresh the reference, runbook, handoff note and exports. | Abhishek |
| **QA-07b/c: setup consistency** | Remove the claim that base requirements alone suffice for tests; correct this repository's TIAToolbox cache default to `data/tiatoolbox`. | Abhishek |
| **QA-07d: recovery scope** | Limit the atomic-write guarantee to probability caches. Result shards are written directly and skipped if present; recovery guidance should validate suspect results and preserve/move a corrupt run before rerunning. | Abhishek, with Ryan for code behavior |
| **QA-07e: archived Colon entrypoint** | Distinguish the generic organ driver from the preserved Colon `colon/run_all.py` wrapper and protocol. | Abhishek |
| **QA-08: checksum shell recipe** | The `grep -vc` summary prints zero but returns exit code 1 when everything is OK. Prefer plain `shasum -a 256 -c SHA256SUMS`, which passed this review. | Ryan |

No BCSS result-table mismatch was found: the frozen validation protocol names the fitted table. The default example YAML is not evidence of the frozen study configuration.

**QA-03:** the BCSS dependency wording was fixed by Ryan. This follow-up corrects the stale root overview: Adrenal results are available; Colon is published in draft PR #3, awaiting main integration. **QA-02/QA-04** remain: the legacy D5 cache-dependent test scope and stale PanNuke guide integration wording need Kashvi's confirmation/revision. The absent legacy cache was not regenerated or silently treated as a pass.

## What can now be marked done

Aakanksha's independent review of the available BCSS guide, branch architecture/runbook, checksums, local links and exports is complete within the scope above. The known-issues register, changelog, dated checklist, task-list status and unsent team/stakeholder drafts have been updated. The December 5 evidence, experiments and existing results page remain intact.

## Remaining work and who unblocks it

| Dependency | Owner action | Aakanksha's follow-up |
| --- | --- | --- |
| Final document revisions | Abhishek fixes QA-07 and merges the reference/runbook; Ryan addresses QA-08; Kashvi resolves/qualifies QA-02 and QA-04 | Check changed content/exports and rerun only affected commands |
| Exact BCSS validation recovery | Ryan supplies durable storage/access for validation probabilities and required recovery inputs; Abhishek integrates the route | Verify hashes and the documented recipient restore, without claiming a full rerun |
| Integrated site and existing video | Urvi supplies the complete site preview/revision, video URL and publishing/rollback notes | Check navigation, downloads, images, mobile view, recipient playback/audio and preserved results page |
| Ownership and access | Repository/resource owners and stakeholder confirm admin access, applicable expiry, 2FA/recovery and retained-data ownership | Record dated confirmation without storing secrets |
| Final release, submission and acknowledgment | Team approves final artifacts/commit and confirms deadline/destination/recipients | Verify approved tag/package, submission receipt and stakeholder response when authorized |

[Publication-state evidence](evidence/2026-12-06/09_publication_state.json) still shows no final tags/releases and no `docs/site/` on reviewed main. Pages serves `/docs` from main. This does not prove final-site readiness or stakeholder access. Colon [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3) remains separate; this QA update does not merge it.

## Repeat the bounded checks

From the reviewed source checkout, use the pinned BCSS environment described in the [BCSS guide](../BCSS/README.md). Substitute its Python path for `python` below:

```sh
python -m pip check
python -m pytest tests -q -rs -p no:cacheprovider
python Project_Docs_D7/BCSS/smoke_check.py
python Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .
python Project_Docs_D7/PanNuke/smoke_check.py
python -m wcsp --help
(cd models/bcss_fullres_unet && shasum -a 256 -c SHA256SUMS)
(cd data/fullres_multiscale_20261115 && shasum -a 256 -c SHA256SUMS)
```

The smoke needs materialized Git LFS dev inputs. The saved-result checks need only the committed result bundles and NumPy. The [evidence directory](evidence/2026-12-06/) records actual commands, environment, timestamps, exit codes and scope. Final-release approval, deployment, submission and stakeholder communication remain separate steps.
