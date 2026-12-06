# Deliverable 7: QA and handoff

**Owner:** Aakanksha Peeru  
**Review date:** 5 December 2026 (America/Los_Angeles)  
**Reviewed source:** `f71f4fe3cc49173c233ca43e3586dd50b47f9400` on `main`  
**Release disposition:** Not ready for final sign-off. Available independent checks are recorded; code failures and missing owner deliverables remain open.

This pack completes the QA and handoff work currently possible from the published repository. It does not certify missing guides, a final website, stakeholder permissions or submission. No new training, parameter sweep or protected test evaluation was run.

## Start here

| Document | What it provides |
| --- | --- |
| [QA report](QA_REPORT.md) | Actual commands, results, environment and limits of the independent review |
| [Known issues and roadmap](KNOWN_ISSUES_ROADMAP.md) | Owner-supplied limitations, new QA findings and concrete closure criteria |
| [Dated handoff checklist](HANDOFF_CHECKLIST.md) | Access, expiry, backup/restore, release, website, video and submission status |
| [Changelog](CHANGELOG.md) | Source-backed changes already delivered, plus this QA work |
| [Owner requests and acknowledgment draft](HANDOFF_REQUESTS.md) | Copy-ready requests and an unsent stakeholder email |
| [Evidence](evidence/2026-12-05/) | Command logs, exit codes, timings, checksums and public-access observations |
| [Machine-readable summary](qa_summary.json) | Check outcomes and remaining sign-off gates |
| [File manifest](manifest.json) | Checksums of this pack and the reviewed source artifacts |

## Assignment coverage

| Assigned responsibility | Work completed now | Remaining dependency |
| --- | --- | --- |
| Independently check both guides | Fresh PanNuke setup, saved-result check, CLI and export review; checks of existing BCSS documentation/results and repository tests | Ryan's dedicated BCSS guide and its final commands/PDF |
| Record QA findings | Reproductions and evidence in this pack | Owners fix their components; QA reruns the affected checks |
| Compile known issues, roadmap and changelog | PanNuke handoff material and published BCSS notes consolidated with provenance | Remaining owners supply their completion notes and accept ownership |
| Complete dated access/expiry/handoff checklist | Every requirement has an observed status, owner and closure evidence | Authenticated stakeholder/access checks, operations reference and final integration |
| Final release/tag and submission checks | Current release/tag inventory and packaging/review gates documented | Approved final commit, tag, site, video and submission receipt |
| Coordinate stakeholder acknowledgment | Review request and response tracker prepared | Verified stakeholder/mentor recipients and authority to send |

Kashvi's [PanNuke handoff](../PanNuke/HANDOFF.md) and exports are present. Ryan's [November 29 BCSS results](../../experiments/bcss_wcsp/results/full512_20261129/README.md) and [checkpoint instructions](../../models/bcss_fullres_unet/README.md) are present. No dedicated BCSS D7 guide, D7 architecture/maintenance reference, D7 operations runbook or `docs/site/` source was present in the reviewed commit. This is a repository observation, not a claim about work on teammates' computers.

## Repeat the lightweight checks

Run from a checkout containing this QA pack, with NumPy installed. The experiment inputs audited here are tied to the reviewed source commit above:

```sh
python Project_Docs_D7/PanNuke/smoke_check.py
python Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .
```

The first recounts Breast results; the second independently recounts BCSS metrics and paired ROI-bootstrap intervals. Neither runs inference or changes archived results. A successful recount does not validate the original model execution or prove patient independence.

For command capture, use a new evidence filename each time:

```sh
python Project_Docs_D7/QA_Handoff/capture_check.py \
  --cwd . --record /tmp/d7-qa-new/pannuke \
  -- python Project_Docs_D7/PanNuke/smoke_check.py
```

The full test and installation commands, including known failures, are in [QA_REPORT.md](QA_REPORT.md). `environment_probe.py` checks the PanNuke-specific `.venv` layout, architecture hashes and channel mapping. It is not a model inference test.

## Integration and preservation

Urvi can integrate these Markdown documents and link the evidence directory into the new project-wide documentation site. Resolve repository-relative links when moving content. Keep the research-results page at `docs/deliverable7/` intact. This pack does not deploy a site or replace any experiment, guide, result or model.

The [team task list](../tasks.md#aakankshas-qa-and-handoff-status--5-december-2026) summarizes finished documents and pending owner actions. [PR #4](https://github.com/urvib3/csci-401-capstone-histopathology/pull/4) records this pack's integration into the shared repository. Documentation integration is separate from the final D7 release, site deployment and stakeholder acknowledgment, which remain explicitly pending. Evidence describes the review at its recorded timestamps; later publication does not retroactively change those observations.

Separately, the user authorized publication of the existing Colon work during this review. The unchanged archive commit `1ac322c` was pushed to `organ-wcsp-colon` and opened as [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3). It adds only 14 Colon files and has not been merged into main. See the [publication receipt](evidence/2026-12-05/24_colon_publication.json). This is not the final D7 release or a rerun of the experiment.
