# Known issues and roadmap

As of **6 December 2026**. Main `3c8f7af`; branch architecture/runbook `55a4dff`. The [follow-up report](QA_FOLLOWUP_2026-12-06.md) records evidence and scope. Guide owners make their own revisions; QA verifies them.

## QA findings and closure status

| ID / priority | Current finding / status | Owner | Closure criterion |
| --- | --- | --- | --- |
| QA-01 / Closed | Ryan implemented solver instrumentation in `1114f22`; full independent suite now **121 passed, zero failures/skips** | Ryan; verified by Aakanksha | Closed by [December 6 test evidence](evidence/2026-12-06/01_full_tests.log); older failures remain historical |
| QA-02 / Medium / Open | Legacy D5 `test_real_outputs` needs uncommitted `cache/tp_2324.npz`; some other legacy tests bypass absent caches | Kashvi, with Aakanksha for legacy artifacts | Document exact recovery or explicitly separate dataset-free and cache-dependent scope; no full legacy verification claimed |
| QA-03 / Closed | Ryan fixed BCSS dependency wording; this QA follow-up fixes the root README's obsolete Colon/Adrenal pending status | Ryan / overview; verified by Aakanksha | Current overview links published results/Colon draft accurately; new branch inconsistency tracked under QA-07 |
| QA-04 / Low / Open | PanNuke guide still describes integration/uncommitted-guide steps despite being on main | Kashvi | Make checked main invocation primary; update HTML/PDF consistently |
| QA-05 / Release dependency | BCSS guide reviewed. Architecture/runbook now available and reviewed on branch, with QA-07 revisions pending. `docs/site/` and final video URL still absent from reviewed main | Abhishek / Urvi | Supply final merged revisions, integrated preview, media URL and completion evidence for final QA |
| QA-06 / Release dependency | No final tag/release; stakeholder access/security/expiry, acknowledgment and actual submission unverified | Repository/resource owners, stakeholder, Aakanksha | Complete dated checklist with real evidence and approval |
| QA-07 / Medium / Open | Architecture/runbook current status still expects 117/4; test dependencies, cache default, atomic-write scope and archived Colon entrypoint need clarification | Abhishek, with Ryan for code behavior | Address [five precise document findings](evidence/2026-12-06/11_document_findings.json), regenerate exports and merge final documents; QA checks revision |
| QA-08 / Low / Open | BCSS checksum summary's `grep -vc` returns 1 when all hashes pass; plain checksum command passes | Ryan | Use a shell recipe that preserves successful checksum exit status; update exports as needed |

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

1. **Before final review:** revise QA-07, clarify QA-02 and resolve minor guide wording/command issues QA-04/QA-08. Merge the final reference/runbook. QA-01 is already closed.
2. **Integration QA:** Urvi supplies the integrated site/video. QA checks final changed documents, links/downloads/media, mobile readability and preservation of the results page; reruns affected checks on the proposed final revision.
3. **Recovery and handoff:** owners provide durable BCSS validation-cache access and recipient restore evidence; stakeholder confirms applicable ownership/admin/security/expiry. Record dates and evidence, never secrets.
4. **After approval:** verify the exact final release/tag and published site, approved package/link, submission receipt and stakeholder acknowledgment.
5. **Future research, outside D7 closeout:** provenance/independent cohorts, improved nucleus geometry, configuration portability and result-write hardening. No new experiments are scheduled here.
