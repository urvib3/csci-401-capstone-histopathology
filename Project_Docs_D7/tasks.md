# Deliverable 7: Task Division

**Internal task division. Website publishing follows the final review checklist below.**

Each person owns one component and provides their own finished content, figures and document exports. Reuse existing work; no new experiment sweeps or separate demo recording are needed.

| Owner | Component | Tasks | Done when |
| --- | --- | --- | --- |
| **Kashvi** | **PanNuke guide** | Setup/dependencies, data and checkpoint downloads, configuration variables, exact run commands and expected outputs. Explain the pipeline, experiments, results, limitations, troubleshooting and how to extend it. Include diagrams and patch examples. | The guide is complete, commands are checked, and website-ready content plus a PDF export are supplied. |
| **Ryan** | **BCSS guide** | Same scope as PanNuke: setup, downloads, configuration, commands, outputs, pipeline, experiments, results, limitations, troubleshooting and extension steps. Include diagrams and before/after examples. | The guide is complete, commands are checked, and website-ready content plus a PDF export are supplied. |
| **Abhishek** | **Architecture and maintenance reference** | System overview, repository map, architecture/data-flow diagrams, design choices, shared CLI/script and data/artifact reference. Write the operations runbook: logs, common failures, backup/restore, recovery and applicable key rotation. | The reference and runbook explain how the system connects, runs and can be maintained; final documents and website content are supplied. |
| **Aakanksha** | **QA and handoff** | Independently check both guides with minimal smoke runs and existing tests; record findings. Compile owner-supplied known issues, roadmap and changelog. Complete the dated access/expiry/handoff checklist, final-release/tag and submission checks. Coordinate stakeholder acknowledgment. | QA evidence and the handoff pack are complete; pending items are identified; submission and stakeholder access are verified. Guide owners fix their own issues. |
| **Urvi** | **GitHub Pages website** | Build the homepage/Quick Start, navigation and simple responsive layout. Integrate finished guides, figures and downloads. Include privacy/research-limitations notes. A presentation video is not required for the website (Aakanksha, 6 December 2026). Configure deployment and document publishing/rollback. Check links, images, downloads and mobile readability. | The complete website preview works and is ready for approval. Other owners provide their own writing and PDF exports. |

## Aakanksha's QA and handoff status — 6 December 2026

The [QA/handoff pack](QA_Handoff/README.md) now includes the [December 6 follow-up](QA_Handoff/QA_FOLLOWUP_2026-12-06.md), reviewed against main `3c8f7af` and Abhishek's branch documents at `55a4dff`. The December 5 report/evidence remains preserved. Final release, stakeholder access and submission are **not** marked complete.

| Responsibility | Finished and available to the team | Pending / next owner action |
| --- | --- | --- |
| Independent QA | **121 shared tests pass**; Ryan's QA-01 fix verified. Both saved-result recounts, four-method BCSS smoke and model/input checksums pass. New BCSS/reference/runbook links and 40 PDF pages reviewed. | Architecture/runbook integrated with QA-07 documentation corrections; Ryan resolves minor QA-08; Kashvi qualifies legacy cache scope and guide wording. Aakanksha checks changed artifacts. |
| Known issues, roadmap and changelog | [Updated register](QA_Handoff/KNOWN_ISSUES_ROADMAP.md) closes QA-01/QA-03, separates new document findings, and retains research limitations. [Changelog](QA_Handoff/CHANGELOG.md) includes Ryan/Abhishek updates. | Owners acknowledge/resolve remaining items and supply final revisions. |
| Access and handoff | [Dated checklist](QA_Handoff/HANDOFF_CHECKLIST.md) includes reviewed recovery procedures and current Pages source. | Durable BCSS validation-cache access; stakeholder/resource-owner admin/security/expiry confirmation and recipient restore. |
| Final integration, release and submission | Review gates and packaging checklist prepared; existing results page preserved. | Documentation hub integrated and linked from the results page. Urvi/team completes final review; team confirms release approval, deadline/destination and actual submission. |
| Stakeholder acknowledgment | [Updated group message, email draft and tracker](QA_Handoff/HANDOFF_REQUESTS.md) ready. | Confirm recipients/final materials, send only when authorized, and record response. Nothing has been sent. |

**Scope:** the new smoke solves one development crop, not a full experiment. Saved-result recounts verify archived arithmetic, not fresh model execution. No new sweep, protected evaluation, final release or site deployment was performed.

## Abhishek's architecture and runbook status — 6 December 2026

| Responsibility | Finished and available to the team | Pending / next owner action |
| --- | --- | --- |
| Architecture and maintenance reference | [Reference](Architecture/README.md) with system overview, repository map, data-flow diagrams, design choices, CLI/script/environment reference and data/artifact map; [HTML](Architecture/index.html) and [PDF](Architecture/Architecture_Reference.pdf). | Integrated into the website from `55a4dff` with the QA-07 corrections. Abhishek reviewed the live site at `a4a8b5e` on 6 December; no changes needed. QA to close QA-07. |
| Operations runbook | [Runbook](Architecture/RUNBOOK.md) covering environments, health check, logs, common failures, backup/restore, recovery and access/expiry/rotation; [HTML](Architecture/runbook.html) and [PDF](Architecture/Operations_Runbook.pdf). | Restore steps and the `verify_validation_cache.py` checker are ready (runbook 6.2); **Ryan** adds the storage location. The **repository owner (Urvi) and stakeholder** confirm the section 8 access rows. |
| QA-01 resolved | Ryan implemented the fix in `1114f22`; Aakanksha independently verified 121 passing tests on `3c8f7af`. | Closed; historical runs remain recorded. |

See the [handoff notes](Architecture/HANDOFF.md) for integration files, checks and the changelog entry.

## Everyone

- Finish and check your own component, including commands, figures, results and limitations.
- Give Aakanksha your known issues, changelog entries and completion evidence.
- Give Urvi finished content and downloads; review your section after integration.
- Keep credentials, datasets, caches, large weights and video files out of ordinary Git commits. Use appropriate download/storage links.
- Mark inapplicable requirements N/A rather than inventing APIs, databases or services.

## GitHub Pages

- Expected URL after configuration: **https://urvib3.github.io/csci-401-capstone-histopathology/**
- The project-wide documentation hub is in `docs/site/`; [build/deployment notes](../docs/site/README.md).
- Preserve the results at `docs/deliverable7/` and their assets. The user-authorized integration adds a documentation link/section to that page; scientific results remain unchanged.
- The site hosts documentation/results; the research code runs separately.

## Final checks

- [ ] Both pipeline guides, architecture/reference, operations runbook, QA summary, known issues/roadmap and changelog are complete.
- [ ] Configuration examples explain required variables; applicable backup/restore, credential rotation and expiration details are documented.
- [ ] Stakeholder repo/service ownership, OWNER/ADMIN access and applicable 2FA/recovery transfer are verified.
- Presentation video: not required for the current website scope, per Aakanksha on 6 December 2026. Earlier dated QA/handoff records describe the prior scope; no playback verification is claimed.
- [ ] After approval, create/verify the final D7 release/tag and publish the reviewed site.
- [ ] Submit one ZIP or top-level link containing the documentation, repo links and completed handoff checklist.
- [ ] Email the stakeholder, cc the mentor, requesting approval/edits within 48–72 hours.
