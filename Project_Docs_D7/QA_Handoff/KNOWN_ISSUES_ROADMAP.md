# Known issues and roadmap

As of **5 December 2026**, source `f71f4fe`. Proposed fix owners below follow the [task division](../tasks.md); they have not acknowledged these new QA findings yet. Guide and code owners make their own fixes. QA records the evidence and verifies the correction.

## New QA findings

| ID / priority | Finding and evidence | Proposed owner | Closure criterion |
| --- | --- | --- | --- |
| QA-01 / High | The same four existing `tests/wcsp/test_iteration_instrumentation.py` tests fail under both the PanNuke setup and BCSS's pinned setup: missing `SolveResult.stats` (two tests), `time_limit=None` crashes in `toulbar2.py`, and no `.iterations.jsonl` is written. Each run has 117 passes and four failures. See test logs in the QA report. | Ryan / shared solver maintainer, coordinated with Abhishek | Implement the intended contract or explicitly revise the unsupported claims/tests; affected tests and the full existing suite pass without deleting tests to hide failures |
| QA-02 / Medium | D5 `test_real_outputs` requires `cache/tp_2324.npz`, absent from a clean clone. Other legacy test functions can conditionally bypass absent data. | Kashvi, with Aakanksha for legacy PanNuke artifacts | Separate dataset-free tests from cache-dependent integration checks; document how to obtain/rebuild the exact cache or mark that scope unavailable |
| QA-03 / Medium | Root README still says Colon and Adrenal are pending. `wcsp/README.md` describes its test command as NumPy-only, while tests import pandas and other packages. | Respective overview/BCSS owners | Update status links and dependency/scope wording; preserve historical experiment descriptions as historical |
| QA-04 / Low | PanNuke quick-start section still includes “after this guide is integrated” and instructions for an uncommitted guide although it is merged. | Kashvi | Use the checked main-branch invocation as the primary route; remove obsolete integration wording and rebuild exports |
| QA-05 / Release blocker | Dedicated BCSS D7 guide, architecture/maintenance reference, operations runbook and new `docs/site/` source were not found on reviewed main. No video URL was found in the searched D7/docs/deliverables Markdown or HTML. | Ryan, Abhishek, Urvi | Supply the artifacts/URL, owner completion evidence and exact revision for QA review |
| QA-06 / Release blocker | Public GitHub API reported no tags/releases. Stakeholder admin access, 2FA/recovery handoff and final acknowledgment have no evidence. | Repository owner, stakeholder, Aakanksha | Complete the dated checklist and get approval before creating the final tag/release or submitting |

## Owner-supplied limitations

These remain limitations even when software tests pass.

| ID / priority | Published issue | Source / owner | Next step |
| --- | --- | --- | --- |
| PN-01 / High | PanNuke requires Python 3.12 at `.venv` and fixed TIAToolbox source paths/hashes. Dependencies are not fully locked. | [PanNuke handoff](../PanNuke/HANDOFF.md), Kashvi | Current setup/hash checks are recorded. Lock a supported environment or provide explicit device/path configuration with regression checks |
| PN-02 / High | Pretrained exposure to fold 2 and patient/slide independence are unverified. | [PanNuke guide, limits](../PanNuke/README.md#limits-and-next-steps), Kashvi | Obtain provenance/identifiers before stronger generalization claims; preserve the current qualification |
| PN-03 / High | Later follow-up code/caches are incomplete on main; paused fold-3 work was incomplete. | PanNuke handoff, Kashvi | Audit and publish that work separately only if authorized; do not claim it is reproduced here |
| PN-04 / Medium | Colon's raw run folder is absent from reviewed main. The preserved commit `1ac322c` is now published on `organ-wcsp-colon`; hash-chain, split and table consistency checks passed. | PanNuke handoff, Aakanksha; [inventory](evidence/2026-12-05/22_colon_archive_inventory.log), [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3) | Review and merge the archive separately, then update guide links/status. Publication is complete; main integration and fresh replay are not claimed |
| PN-05 / Medium | Nucleus relabeling preserves detector outlines and cannot repair missed/false nuclei or boundaries. | PanNuke guide, Kashvi | Keep this limitation visible; evaluate geometry changes as a distinct future experiment |
| PN-06 / High | Later allowed-class sweeps reused an inspected test cohort; 0.451867 is exploratory. | PanNuke guide, Kashvi | Preserve exploratory labeling; independent confirmation requires a separately approved protocol |
| BC-01 / High | November 29 validation reused a previously inspected cohort. | [BCSS result notes](../../experiments/bcss_wcsp/results/full512_20261129/README.md), Ryan | Describe it as exploratory confirmation; do not relabel it an unseen test |
| BC-02 / High | Full BCSS replay needs validation probability caches/raw data not included in the repo; checkpoint availability alone is insufficient. | BCSS result and [model notes](../../models/bcss_fullres_unet/README.md), Ryan | Supply durable access and checksum-based recovery instructions in the BCSS guide/runbook |
| BC-03 / Medium | Frozen BCSS runs depend on recorded historical sources; updating source files previously interrupted jobs. | [BCSS experiments](../../experiments/bcss_wcsp/README.md), Ryan / Abhishek | Keep source recovery and hash checks; document recovery without replacing current source or weakening checks |
| BC-04 / Medium | Local stationarity and the finite region-proposal budget do not prove global optimality. | BCSS result notes, Ryan | Retain the distinction in guide, website and presentation |

## Ordered roadmap

1. **Before final review:** owners resolve QA-01 and document QA-02; deliver missing guides/reference/runbook and video link. Update stale overview wording.
2. **Integration QA:** rerun affected tests on the proposed final commit; check both final guides, integrated page links/downloads/media and mobile readability. Verify the legacy D7 page is preserved.
3. **Handoff:** stakeholder and repository owner confirm access, applicable expiry/2FA/recovery and backup/restore. Record acknowledgment with dates and evidence, never passwords or recovery codes.
4. **After approval:** create and verify the final release/tag, publish the reviewed site, package or link the approved materials, and record the actual submission receipt.
5. **Future research, outside D7 closeout:** provenance/independent cohorts, improved nucleus geometry and configuration portability. These are proposals, not scheduled or completed experiments.
