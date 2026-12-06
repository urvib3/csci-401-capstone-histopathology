# Owner requests and acknowledgment draft

Prepared 5 December 2026. **Drafts only: no group message or email has been sent.**

## Team update to copy after reviewing this pack

I pulled main and completed the available D7 QA checks. PanNuke's saved-result smoke check reproduces all 23 scores and its reported intervals. The independent BCSS recount also reproduces the five published method scores and the ROI-bootstrap intervals. The QA pack records setup, tests, known issues and the dated handoff checklist.

There are open solver/instrumentation test failures and a cache-dependent legacy PanNuke test. Please use the exact logs and closure criteria in `Project_Docs_D7/QA_Handoff/QA_REPORT.md` and `KNOWN_ISSUES_ROADMAP.md` when fixing or documenting them.

My original Colon archive is now on `organ-wcsp-colon`, with [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3) for review. It publishes the existing 105/52/106-patch experiment; no new experiment was run. My D7 documents and pending items are linked from the [team task list](../tasks.md#aakankshas-qa-and-handoff-status--5-december-2026) and [QA/handoff overview](README.md).

- **Kashvi:** review the PanNuke findings, confirm the supported dependency/setup route and provide the final revised guide/export if changes are needed. Clarify the cache-dependent legacy test scope.
- **Ryan:** provide the dedicated BCSS guide/PDF, exact supported setup and minimal smoke command, known issues and completion evidence. Review the shared solver test failures and identify the appropriate fix owner.
- **Abhishek:** provide the architecture/reference and operations runbook, including artifact recovery, backup/restore, relevant access/expiry details and known issues.
- **Urvi:** provide the integrated preview/revision, publishing/rollback instructions and final video link. Keep the existing `/deliverable7/` page intact.
- **Repository owner/team:** confirm the stakeholder and mentor recipients, deadline/submission destination, final release naming and who can verify admin/security access.

Please return your final paths/commit, completion evidence, known issues and changelog entry. I can then complete the remaining integration and sign-off checks. Public website reachability has been checked, but final stakeholder access and video playback are still pending.

## Stakeholder email: prepare after final review, do not send yet

**To:** [verified stakeholder address]  
**Cc:** [verified mentor address]  
**Subject:** CSCI 401 histopathology project: Deliverable 7 handoff review

Hello [stakeholder name],

Please review our Deliverable 7 handoff at [approved top-level documentation link]. It includes the PanNuke and BCSS guides, architecture and maintenance reference, operations runbook, QA evidence, known issues and roadmap, changelog, and presentation video.

The approved source revision is [commit], with release [tag/release URL]. Our QA summary is at [link]. Any accepted limitations are listed at [link]; please also confirm that you can access the repository, documentation, downloads and video with your intended account.

Could you send approval or requested edits by [date/time, 48-72 hours after actual sending]? We will record and address your feedback before marking the handoff accepted.

Thank you,
Aakanksha, on behalf of the CSCI 401 histopathology team

Before sending, replace every bracketed field and ensure the listed materials and approved release actually exist. If the team needs a preliminary review first, explicitly label it preliminary and list the remaining items instead of asserting a complete handoff.
