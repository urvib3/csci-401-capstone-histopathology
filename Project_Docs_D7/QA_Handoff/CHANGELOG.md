# Deliverable 7 changelog

Updated **6 December 2026** from published commits and owner notes. This is a sourced handoff history, not a release announcement.

| Date | Component / attribution | Delivered change | Evidence |
| --- | --- | --- | --- |
| 2026-11-23 | Existing D7 results site / team | Preserved research-results snapshot, method diagrams and patch figures | `55e92a5`, `deliverables/deliverable_7.md`, `docs/deliverable7/` |
| 2026-11-30 | BCSS / Ryan | Completed full-resolution correction evidence, four fixed validation arms, frozen-source recovery helper and portable result bundle; shared the selected checkpoint through Git LFS | `9c57ea8`; [BCSS results](../../experiments/bcss_wcsp/results/full512_20261129/README.md); [model](../../models/bcss_fullres_unet/README.md) |
| 2026-12-02 | D7 planning / Kashvi | Published component ownership and final review/submission requirements | `07cca97`; [tasks](../tasks.md) |
| 2026-12-02 | PanNuke / Kashvi | Merged previously completed Breast experiment code, frozen configurations and saved results into main; this was publication, not a new test run | `addcd21`; [Breast archive](../../experiments/pannuke_wcsp/organ_wcsp/breast/) |
| 2026-12-02 | PanNuke guide / Kashvi | Added setup/replay guide, HTML/PDF exports, pipeline and patch figures, read-only smoke checker and scoped verification evidence | `f71f4fe`; [owner handoff](../PanNuke/HANDOFF.md) |
| 2026-12-05 | QA and handoff / Aakanksha workstream | Pulled reviewed main; checked clean setup and available commands, saved metrics/intervals, existing tests, local links, exported PDF and public access; compiled findings and dated handoff material for review on `d7-qa-handoff` | This QA pack and [evidence](evidence/2026-12-05/) |
| 2026-12-05 | Colon archive / Aakanksha | Under explicit user authorization, pushed the original `1ac322c` archive to `organ-wcsp-colon` and opened a draft PR; 14 added files, no new experiment run and no main merge | [Draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3), [publication receipt](evidence/2026-12-05/24_colon_publication.json) |
| 2026-12-05 | D7 documentation integration / Aakanksha | Added root README navigation and a dated task-list summary separating completed QA/handoff documents from pending owner actions; retained the original review evidence and final-release gates | [Task status](../tasks.md#aakankshas-qa-and-handoff-status--6-december-2026), [PR #4](https://github.com/urvib3/csci-401-capstone-histopathology/pull/4) |
| 2026-12-06 | BCSS / Ryan | Implemented solver instrumentation and null-time-limit handling; supplied BCSS guide, PDF/HTML, figures, smoke checker and completion notes | `1114f22`, `f631c21`, `3c8f7af`; [BCSS handoff](../BCSS/HANDOFF.md) |
| 2026-12-06 | Architecture / Abhishek | Reference, diagrams and operations runbook available on `type-set-sweep`, not merged; reviewed as branch deliverables | [Branch snapshot `55a4dff`](https://github.com/urvib3/csci-401-capstone-histopathology/tree/55a4dff79f889b08e01765f0446151155e839815/Project_Docs_D7/Architecture) |
| 2026-12-06 | QA follow-up / Aakanksha | Independently verified 121 tests, saved recounts, four-method BCSS smoke and hashes; reviewed 85 local references/40 new PDF pages, closed QA-01, documented owner revisions and refreshed handoff status | [Follow-up report](QA_FOLLOWUP_2026-12-06.md), [evidence](evidence/2026-12-06/) |

No final D7 release/tag, website publication, submission or stakeholder acknowledgment was created by this QA work. Add those entries only after the corresponding action and evidence exist.

## Entries still needed from owners

- Abhishek: revised/merged architecture and runbook receipt (branch delivery recorded above).
- Ryan: durable validation-cache storage and recovery/access confirmation; minor guide command revision.
- Kashvi: final legacy-test scope and guide wording revisions.
- Urvi: integrated site, deployment/rollback note and final media/access verification.
- Repository/resource owners and stakeholder: approved revision, recipient restore/access acknowledgment and release/submission evidence.
