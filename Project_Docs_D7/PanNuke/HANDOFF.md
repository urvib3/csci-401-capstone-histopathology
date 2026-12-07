# PanNuke: Integration and QA Handoff

## Files for Urvi

- `README.md`: full website-ready guide; keep relative links and headings when integrating.
- `index.html`: standalone rendered content preview, not a deployed website or replacement for the D7 page.
- `PanNuke_HowTo.pdf`: downloadable export of the same guide.
- `assets/`: pipeline diagram, saved family plot and selected correction/failure figures. Copy this directory with the content.
- `smoke_check.py` and `smoke_report.json`: read-only verification tool and current evidence.
- `build_exports.py`: rebuild HTML/PDF after editing the Markdown. Documentation-export dependencies: `reportlab`, `pillow`.

The research code was merged and pushed to `main` at `addcd21`. Publish the documentation only after review. This content makes no new live-site claim.

## Checks for Aakanksha

1. Follow section 2 in a clean clone: NumPy-only saved-artifact check. Expected 168/84/169 split, 23 methods, winner 0.448441 and gain +0.016093 vs raw TP.
2. Verify fresh Python 3.12 `.venv` setup and wrapper `--help`. Confirm the installed TIAToolbox 2.1.2 source paths; compare architecture hashes from the inference receipt.
3. Verify the data download and checkpoint SHA256 if fresh inference is in scope. CPU omits `--gpu`; that flag is Apple MPS-only.
4. For reconstruction, follow the fresh sibling-folder recipe. Do not delete or rerun the archived frozen/test stage. A replay uses known patch IDs and is not new independent test evidence.
5. Record failures and the actual environment. Do not mark full inference/cache-dependent validation complete on the strength of the lightweight check. Section 10 now explicitly separates the nine synthetic D5 unit tests from the unavailable real-output cache check (QA-02).

## Verification completed for this guide

- Source review of setup paths, CLI choices, objectives, selection and stage guards.
- Wrapper `--help` ran successfully.
- `smoke_check.py` passed on the working copy and the isolated merged-main checkout: split/exclusions, fit-prior membership, frozen/source hashes, eight family configs, 23 pooled saved scores and the winner's three ordinary 5,000-resample intervals.
- PDF pages rendered and inspected; HTML/local assets checked by the export workflow. See `verification.json` for exact scope.

Fresh dependency installation, checkpoint/data downloads, model inference, full replay and the legacy full validator were not rerun. Independent new-developer setup verification and public-site integration remain team tasks.

## Known issues and next steps

| Priority | Issue | Next step |
| --- | --- | --- |
| High | Full inference still depends on fixed Python 3.12/TIAToolbox source paths and matching architecture hashes | Verify the clean environment; later make model/device loading configurable with explicit regression checks |
| High | Fold-2 pretrained exposure and patient/slide independence are unverified | Obtain provenance/identifiers before generalization claims |
| High | Later follow-up code and caches are not fully published; a paused fold-3 run was incomplete | Audit and publish separately if authorized; do not claim the guide reproduces it |
| Medium | Historical temporary package/cache directories may no longer exist | Recreate a durable local environment and caches; never rely on those `/tmp` paths |
| Medium | Colon raw run folder is not published in the reviewed main snapshot; the old top-level overview has stale pending statuses | The guide links the newer team summary and published Adrenal evaluation. Request the Colon archive from its owner; do not infer its raw-TP improvement or claim independent verification |
| Medium | The winning method cannot repair missing/incorrect nucleus outlines | Keep limitations explicit; test any geometry changes as a separate experiment |
| Medium | Same test cohort was inspected for later allowed-class sweeps | Treat 0.451867 as exploratory until independent confirmation |

## Changelog entry

2 December 2026: prepared PanNuke handoff guide, web/PDF exports, pipeline and patch figures, exact archive/replay instructions, output schemas, troubleshooting and extension guidance. Added a read-only saved-artifact smoke check and evidence. No new model training, tuning, protected test evaluation or paused-run resumption.

Documentation update: added the three-organ selection rationale, sourced Colon/Adrenal summary (including the Adrenal raw-TP comparison), a short earlier-experiment history, and a plain-language explanation of the saved-results smoke check. Preserved the user's edited introduction.

## 6 December 2026: PanNuke QA follow-up

- QA-04: made the committed main-branch smoke command the primary quick start; removed obsolete uncommitted-guide instructions.
- QA-02: documented exact D5 cache/prediction dependencies and the missing recovery bundle. Full real-output verification remains unavailable; the guide gives a separate explicit nine-test synthetic command. No archived test or experiment was changed.
- The independent QA reports verify fresh setup, saved scores and the shared 121-test suite. These do not certify legacy real-image caches or fresh inference.
- Rebuilt the HTML/PDF and synchronized the generated `docs/site/PanNuke/` copies. The dated verification record documents this update. QA owners can review these closure changes without rewriting earlier evidence.
