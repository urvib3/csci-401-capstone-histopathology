# Architecture and Runbook: Integration and QA Handoff

## Files for Urvi

- `README.md`: architecture and maintenance reference (website-ready Markdown; keep relative links and headings).
- `RUNBOOK.md`: operations runbook.
- `index.html`, `runbook.html`: standalone rendered pages. Links to other repository files point to GitHub `main`; links between the two pages and to the PanNuke guide stay relative.
- `Architecture_Reference.pdf`, `Operations_Runbook.pdf`: downloadable exports.
- `assets/`: four diagrams as SVG (web) and PNG (PDF). Copy this directory with the pages.
- `verify_validation_cache.py`: read-only check of a restored BCSS validation cache against the November 29 protocol hashes (runbook 6.2). Standard library only.
- `make_diagrams.py`, `build_exports.py`: rebuild diagrams and exports after editing the Markdown. Documentation-only dependencies: `matplotlib`, `reportlab`, `pillow`.

```sh
python Project_Docs_D7/Architecture/make_diagrams.py
python Project_Docs_D7/Architecture/build_exports.py
```

## Checks for Aakanksha

1. Run the runbook section 3 health check on a fresh clone. Current expectation after `1114f22`: both `SHA256SUMS` files OK, pytest 121 passed / zero failures or skips, PanNuke smoke `"passed": true`, BCSS recount `"passed": true`, `python -m wcsp --help` lists seven commands.
2. Spot-check the reference's command and environment-variable tables against `wcsp/cli.py`, `wcsp/config.py` and the SLURM scripts.
3. Confirm the access table (runbook section 8) with the repository owner and stakeholder. It records who controls each resource, not whether access was transferred.

## Verification done for these documents (6 December 2026, `main` at `c285a66` merged into `type-set-sweep`)

- Ran the full health check locally (macOS ARM64, Python 3.12.12): LFS checksums OK for `best.pt` and all 185 dev inputs; pytest 117 passed, 4 failed (the QA-01 tests); PanNuke smoke and BCSS recount both passed; CLI help OK.
- Read the code behind every claim about paths, environment variables, skip/atomic-write behaviour, stage guards, frozen-source recovery and the solver factory.
- Confirmed with the GitHub API that Pages serves `/docs` from `main`.
- Rendered both PDFs (10 and 7 pages) and checked them for clipped tables, missing diagrams and unrenderable characters.

Not done: no experiments, inference, CARC jobs or restore-from-scratch were run. Access/expiry rows describe ownership; they are not verified handoffs.

## Answers to open handoff items assigned to Abhishek

| Item | Answer |
| --- | --- |
| Architecture/reference and data/artifact map | `README.md` sections 1 to 9 |
| Operations runbook (logs, failures, backup/restore, recovery, rotation) | `RUNBOOK.md` sections 4 to 8 |
| QA-01 fix owner | Ryan implemented the contract in `1114f22`. Independent QA on `3c8f7af` recorded 121 passes; closed. The original diagnosis/run above is retained as history. |
| BC-03 source recovery | Runbook section 7.3 |
| BCSS raw data and validation caches (with Ryan) | Raw data: public, restored by the download/prepare scripts (runbook 6.2). Validation caches: still no durable link (6 December 2026). Runbook 6.2 now names the exact files, has a marked slot for Ryan's storage location/owner/retention, and a checker (`verify_validation_cache.py`) for either restore route. Ryan to supply storage. |
| CARC/Discovery access | Three allocations are hard-coded (`biyik_1165`, `dilkina_1463`, `jessetho_1732`). Continued use needs the stakeholder's own allocation (runbook 8). |
| Application API keys, database, live service | Confirmed N/A: none exist in the code or configs (runbook 1 and 8). |

## Changelog entry

6 December 2026: added the architecture and maintenance reference (system overview, repository map, BCSS/PanNuke data flow, package structure, design choices, command/config/environment reference, data and artifact map, testing, extension points) and the operations runbook (environments, health check, logs, common failures, backup/restore tiers and procedures, recovery for SLURM arrays, frozen BCSS sources, PanNuke archives and the website, access/expiry/rotation, maintainer known issues). Added four diagrams with HTML and PDF exports. Diagnosed QA-01. No code, experiment or result files changed.

## Website integration follow-up — 6 December 2026

Aakanksha integrated the documents from Abhishek's branch commit `55a4dff` into the website at the user's request. Abhishek remains the original author. Integration edits resolve QA-07: current 121/0 expectations, consistent test dependencies, repository cache default, probability-cache versus result-write guarantees, and the preserved Colon entrypoint. HTML/PDF exports were regenerated; the original verification run above was not rewritten as a new run.

The hub is served at `/site/` and linked from `/deliverable7/`. See [site build and deployment notes](../../docs/site/README.md) and the generated source manifest. Video, stakeholder access/restore, final release and submission remain pending; publication is not final handoff acceptance.

## Owner review of the integrated site — 6 December 2026

Abhishek reviewed the published architecture reference and runbook against `main` at `a4a8b5e`, after Aakanksha's integration (PR #6) and the video-scope change (PR #7).

- **Live site:** Pages built `a4a8b5e`. The live `site/Architecture/` HTML and both PDFs are byte-identical to `main`; every link on both pages returned HTTP 200. Rerunning `scripts/build_d7_handoff_site.py` produced no diff, and `scripts/check_d7_handoff_site.py` passed.
- **Integration edits:** all five QA-07 findings (a to e) are addressed correctly. Owner agrees with the corrected wording, and QA-07 can be closed once QA confirms.
- **Health check on `a4a8b5e`** (macOS ARM64, Python 3.12): both checksum files OK, `pytest tests` 121 passed, PanNuke smoke and BCSS recount passed, CLI help OK. Plain `pytest` from the repository root also collects legacy experiment tests that need caches not in Git (QA-02). The runbook command `pytest tests` is the supported one.
- **Added after review:** a concrete validation-cache restore procedure, with a slot for Ryan's link (runbook 6.2), and `verify_validation_cache.py`. Exports and site copies were regenerated.

Still open, and not for this owner to close: Ryan's durable validation-cache location; the repository owner's and stakeholder's confirmation of the runbook section 8 access rows; and a recipient restore check.
