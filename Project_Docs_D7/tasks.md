# Deliverable 7: Task Division

**Internal task division. Website publishing follows the final review checklist below.**

Each person owns one component and provides their own finished content, figures and document exports. Reuse existing work; no new experiment sweeps or separate demo recording are needed.

| Owner | Component | Tasks | Done when |
| --- | --- | --- | --- |
| **Kashvi** | **PanNuke guide** | Setup/dependencies, data and checkpoint downloads, configuration variables, exact run commands and expected outputs. Explain the pipeline, experiments, results, limitations, troubleshooting and how to extend it. Include diagrams and patch examples. | The guide is complete, commands are checked, and website-ready content plus a PDF export are supplied. |
| **Ryan** | **BCSS guide** | Same scope as PanNuke: setup, downloads, configuration, commands, outputs, pipeline, experiments, results, limitations, troubleshooting and extension steps. Include diagrams and before/after examples. | The guide is complete, commands are checked, and website-ready content plus a PDF export are supplied. |
| **Abhishek** | **Architecture and maintenance reference** | System overview, repository map, architecture/data-flow diagrams, design choices, shared CLI/script and data/artifact reference. Write the operations runbook: logs, common failures, backup/restore, recovery and applicable key rotation. | The reference and runbook explain how the system connects, runs and can be maintained; final documents and website content are supplied. |
| **Aakanksha** | **QA and handoff** | Independently check both guides with minimal smoke runs and existing tests; record findings. Compile owner-supplied known issues, roadmap and changelog. Complete the dated access/expiry/handoff checklist, final-release/tag and submission checks. Coordinate stakeholder acknowledgment. | QA evidence and the handoff pack are complete; pending items are identified; submission and stakeholder access are verified. Guide owners fix their own issues. |
| **Urvi** | **GitHub Pages website** | Build the homepage/Quick Start, navigation and simple responsive layout. Integrate finished guides, figures and downloads. Include privacy/research-limitations notes and the existing presentation-video link. Configure deployment and document publishing/rollback. Check links, images, downloads, video and mobile readability. | The complete website preview works and is ready for approval. Other owners provide their own writing and PDF exports. |

## Aakanksha's QA and handoff status — 5 December 2026

The [QA/handoff pack](QA_Handoff/README.md) contains the work completed against repository snapshot `f71f4fe`, with evidence and remaining dependencies. Documentation delivery does **not** mean the final release, stakeholder access or submission has been approved.

| Responsibility | Finished and available to the team | Pending / next owner action |
| --- | --- | --- |
| Independent QA | Fresh PanNuke and BCSS environments; saved-result checks; existing tests; available guide links and PanNuke PDF review. See [QA report](QA_Handoff/QA_REPORT.md). | Ryan supplies the final BCSS guide/export; code owners address four shared test failures and clarify the legacy PanNuke cache requirement; Aakanksha reruns affected checks. |
| Known issues, roadmap and changelog | [Issue register and roadmap](QA_Handoff/KNOWN_ISSUES_ROADMAP.md) and [sourced changelog](QA_Handoff/CHANGELOG.md) compiled from available owner materials. | Remaining owners provide final known issues, completion evidence and changelog entries. |
| Access and handoff checklist | [Dated checklist](QA_Handoff/HANDOFF_CHECKLIST.md) records observed checks, unknowns and the evidence needed to close each item. | Abhishek supplies the reference/runbook; resource owners and stakeholder verify applicable access, expiry, recovery and restore details. |
| Final integration, release and submission | Review gates and packaging/submission checklist prepared; existing results page preserved. | Urvi supplies the integrated site/video; team approves the final release and records actual submission. Aakanksha performs final QA when those artifacts exist. |
| Stakeholder acknowledgment | [Team requests, email draft and response tracker](QA_Handoff/HANDOFF_REQUESTS.md) prepared. | Confirm recipients and final materials, then send the authorized request and record the response; no email has been sent. |

**Verification summary:** PanNuke's 23 saved method scores and BCSS's five saved method scores were reproduced. The shared suite returned **117 passes and four failures in each environment**; the four failures are the same tests, not eight distinct failures. One separate legacy PanNuke test needs a missing cache. These findings are recorded for follow-up; no experiment was rerun and final sign-off remains pending.

## Abhishek's architecture and runbook status — 6 December 2026

| Responsibility | Finished and available to the team | Pending / next owner action |
| --- | --- | --- |
| Architecture and maintenance reference | [Reference](Architecture/README.md) with system overview, repository map, data-flow diagrams, design choices, CLI/script/environment reference and data/artifact map; [HTML](Architecture/index.html) and [PDF](Architecture/Architecture_Reference.pdf). | Urvi integrates the content; Aakanksha reviews it. |
| Operations runbook | [Runbook](Architecture/RUNBOOK.md) covering environments, health check, logs, common failures, backup/restore, recovery and access/expiry/rotation; [HTML](Architecture/runbook.html) and [PDF](Architecture/Operations_Runbook.pdf). | Ryan supplies a durable link for the BCSS validation caches; the repository owner and stakeholder verify the access rows. |
| QA-01 owner question | Diagnosis and recommended fix in [runbook section 9](Architecture/RUNBOOK.md#9-known-issues-for-maintainers); recommended owner Ryan. | Ryan implements the instrumentation contract; Aakanksha reruns the tests. |

See the [handoff notes](Architecture/HANDOFF.md) for integration files, checks and the changelog entry.

## Everyone

- Finish and check your own component, including commands, figures, results and limitations.
- Give Aakanksha your known issues, changelog entries and completion evidence.
- Give Urvi finished content and downloads; review your section after integration.
- Keep credentials, datasets, caches, large weights and video files out of ordinary Git commits. Use appropriate download/storage links.
- Mark inapplicable requirements N/A rather than inventing APIs, databases or services.

## GitHub Pages

- Expected URL after configuration: **https://urvib3.github.io/csci-401-capstone-histopathology/**
- Build the project-wide site separately, proposed source: `docs/site/`.
- Leave `docs/deliverable7/index.html` and its assets unchanged. Preserve its separate path when publishing.
- The site hosts documentation/results; the research code runs separately.

## Final checks

- [ ] Both pipeline guides, architecture/reference, operations runbook, QA summary, known issues/roadmap and changelog are complete.
- [ ] Configuration examples explain required variables; applicable backup/restore, credential rotation and expiration details are documented.
- [ ] Stakeholder repo/service ownership, OWNER/ADMIN access and applicable 2FA/recovery transfer are verified.
- [ ] Existing presentation video serves as the demo, per TA confirmation; playback, audio, access and absence of exposed secrets are checked.
- [ ] After approval, create/verify the final D7 release/tag and publish the reviewed site.
- [ ] Submit one ZIP or top-level link containing the documentation, video/link, repo links and completed handoff checklist.
- [ ] Email the stakeholder, cc the mentor, requesting approval/edits within 48–72 hours.
