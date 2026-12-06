# Deliverable 7 changelog

Compiled **5 December 2026** from published commits and owner notes. This is a sourced handoff history, not a release announcement.

| Date | Component / attribution | Delivered change | Evidence |
| --- | --- | --- | --- |
| 2026-11-23 | Existing D7 results site / team | Preserved research-results snapshot, method diagrams and patch figures | `55e92a5`, `deliverables/deliverable_7.md`, `docs/deliverable7/` |
| 2026-11-30 | BCSS / Ryan | Completed full-resolution correction evidence, four fixed validation arms, frozen-source recovery helper and portable result bundle; shared the selected checkpoint through Git LFS | `9c57ea8`; [BCSS results](../../experiments/bcss_wcsp/results/full512_20261129/README.md); [model](../../models/bcss_fullres_unet/README.md) |
| 2026-12-02 | D7 planning / Kashvi | Published component ownership and final review/submission requirements | `07cca97`; [tasks](../tasks.md) |
| 2026-12-02 | PanNuke / Kashvi | Merged previously completed Breast experiment code, frozen configurations and saved results into main; this was publication, not a new test run | `addcd21`; [Breast archive](../../experiments/pannuke_wcsp/organ_wcsp/breast/) |
| 2026-12-02 | PanNuke guide / Kashvi | Added setup/replay guide, HTML/PDF exports, pipeline and patch figures, read-only smoke checker and scoped verification evidence | `f71f4fe`; [owner handoff](../PanNuke/HANDOFF.md) |
| 2026-12-05 | QA and handoff / Aakanksha workstream | Pulled reviewed main; checked clean setup and available commands, saved metrics/intervals, existing tests, local links, exported PDF and public access; compiled findings and dated handoff material for review on `d7-qa-handoff` | This QA pack and [evidence](evidence/2026-12-05/) |
| 2026-12-05 | Colon archive / Aakanksha | Under explicit user authorization, pushed the original `1ac322c` archive to `organ-wcsp-colon` and opened a draft PR; 14 added files, no new experiment run and no main merge | [Draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3), [publication receipt](evidence/2026-12-05/24_colon_publication.json) |
| 2026-12-05 | D7 documentation integration / Aakanksha | Added root README navigation and a dated task-list summary separating completed QA/handoff documents from pending owner actions; retained the original review evidence and final-release gates | [Task status](../tasks.md#aakankshas-qa-and-handoff-status--5-december-2026), [PR #4](https://github.com/urvib3/csci-401-capstone-histopathology/pull/4) |

No final D7 release/tag, website publication, submission or stakeholder acknowledgment was created by this QA work. Add those entries only after the corresponding action and evidence exist.

## Entries still needed from owners

- Ryan: final dedicated BCSS guide/export and known-issues/completion note.
- Abhishek: architecture/reference and operations runbook, including maintenance changes and applicable recovery details.
- Urvi: project-wide site integration, deployment/rollback note, final media/access verification.
- Repository owner and stakeholder: final approved revision, access acknowledgment and release/submission evidence.
