# Dated access, expiry and handoff checklist

**Checked:** 6 December 2026, America/Los_Angeles
**QA coordinator:** Aakanksha Peeru
**Source reviewed:** `3c8f7af954d2bdac576209a8e3d43cc77f343873`; architecture/runbook reviewed on branch `55a4dff`
**Decision:** Final sign-off pending. “Pending” means not verified; it never means implicitly approved.

## Deliverables and QA

| Item | Status on review date | Owner / evidence needed to close |
| --- | --- | --- |
| PanNuke guide, HTML, PDF and figures | Present; independent checks scoped in QA report | Kashvi resolves guide findings and supplies final revision |
| Dedicated BCSS guide and export | Independently reviewed; four-method smoke and 23 PDF pages pass scoped checks | Ryan resolves minor QA-08 checksum recipe; see follow-up report |
| Architecture/reference and data/artifact map | Branch snapshot reviewed, including links, diagram exports and all 10 PDF pages | QA-07 corrections integrated in PR #6 (`f8263a1`); Abhishek reviewed the live site at `a4a8b5e` on 6 Dec and agrees. QA confirms closure |
| Operations runbook | Branch document and seven PDF pages reviewed; health-check commands verified against current main | Corrections merged (PR #6); owner reviewed on 6 Dec. Validation-cache restore steps and checker added (runbook 6.2). Recipient restore remains pending |
| Existing automated tests | 121 shared tests pass; QA-01 closed. Separate legacy cache scope remains open | Kashvi qualifies QA-02; QA checks affected changes on final revision |
| Known issues, roadmap and changelog | Compiled from available owner sources | Remaining owners review and acknowledge their entries |
| Project-wide site | Pending integration; `docs/site/` absent in reviewed commit | Urvi supplies preview/revision and deployment/rollback instructions |
| Existing D7 results page | Public URL returned HTTP 200; local source preserved | Recheck path and visual contents after new site deployment |
| Original Colon archive | Published separately as [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3), unchanged commit `1ac322c`; not merged | Team reviews archive; guide links can target the published branch until main integration |

## Access, ownership and expiry

No passwords, tokens, private keys, backup codes or session cookies belong in this checklist.

| Resource | Observed access / ownership | Expiry / transfer status | Required evidence / proposed owner |
| --- | --- | --- | --- |
| GitHub repository | Public `urvib3/csci-401-capstone-histopathology`, default `main`; anonymous HTTP 200 and API metadata checked | No repository expiry documented; stakeholder OWNER/ADMIN role **unverified** | Repository owner + stakeholder show intended role and successful sign-in/access; record date and approver, not credentials |
| GitHub account/security | Public account name is not proof of stakeholder admin or recovery control | 2FA, recovery and any fine-grained token/SSH-key expiry **unverified** | Repository owner confirms applicable controls and expiry/rotation owner privately; no secret values copied |
| GitHub Pages | Root and `/deliverable7/` returned HTTP 200; API says Pages enabled | API confirms source `main:/docs`; new handoff site, stakeholder publishing access and rollback exercise **unverified** | Urvi documents source/build/deploy/rollback and stakeholder access; QA checks final deployed revision |
| PanNuke data and checkpoint | Official download endpoints returned HTTP 200 to HEAD | No durable expiry stated by repo; temporary signed download redirect is not a handoff URL | Kashvi supplies durable public URLs/checksums and usage conditions; checkpoint bytes/inference pending in this QA scope |
| BCSS model | Local Git LFS payload has 147,627,952 bytes and matches published SHA256 | Public download/storage owner continuity not separately certified | Ryan documents durable recovery; stakeholder verifies their own download access |
| BCSS raw data and validation caches | Cached validation inputs not available in clean review clone | Storage/access/retention and any grant expiry **unknown** | Ryan supplies durable validation-cache storage. Abhishek's recovery instructions and read-only checker are ready (runbook 6.2) and need only the storage location. Recipient verifies restore/access |
| CARC/Discovery | Scripts hard-code allocations `biyik_1165`, `dilkina_1463` and `jessetho_1732` (runbook 8); no login performed | Stakeholder allocation/access and expiry **unknown** | Resource owner confirms if continued HPC use is required, with access and renewal owner/date |
| Presentation video | No URL found in reviewed D7/docs/deliverables text | Access/expiry **unknown** | Team/Urvi supplies final video URL and sharing policy; QA verifies recipient playback and audio |
| Application API keys, database, live inference service | **N/A for the documented local research + static-site delivery** | No application secret rotation or database migration invented | Abhishek confirmed N/A on 6 Dec: no keys, database or hosted service in the code or configs (runbook 1 and 8). Reassess if a new hosted service is added |

Anonymous reachability is not proof of stakeholder login, admin role, media playback, dataset permissions or account recovery. An undocumented expiry is **unknown**, not “never expires.”

## Backup, restore and recovery

- [x] Reviewed sources and evidence are tied to an exact commit and checksums.
- [x] Published BCSS checkpoint bytes match the documented digest.
- [x] Reviewed Abhishek's branch backup/restore and recovery procedures and current-main health-check commands.
- [x] QA-07 corrections merged in PR #6; Abhishek reviewed the published runbook on 6 December 2026 (QA confirms).
- [ ] Owners identify which data/caches must be retained, where they live, who can recover them and applicable expiry/retention.
- [ ] Stakeholder or designated maintainer performs the documented restore/check on their own account/environment and records the result.
- [ ] Applicable credential rotation/revocation is completed by account owners, with evidence of access continuity. Mark N/A only with a reason; do not rotate credentials merely to fill a checkbox.

## Final release and site gates

The public GitHub API again returned **no releases and no tags** on December 6; see [publication-state evidence](evidence/2026-12-06/09_publication_state.json). No final tag was created.

- [ ] Resolve open release-blocking findings, or record a specific approved exception and limitation.
- [ ] Assemble final owner-approved guides, exports, architecture reference, runbook, QA evidence, issues/roadmap and changelog.
- [ ] Confirm the actual final commit, release/tag name and approving stakeholder. No final name or commit is assumed here.
- [ ] Obtain approval to release and publish, as required by [tasks.md](../tasks.md).
- [ ] Create the approved tag/release; verify the tag resolves to that exact commit and record the release URL.
- [ ] Urvi publishes the approved site and verifies rollback. QA checks links, images, downloads, mobile readability and preservation of `/deliverable7/`.
- [ ] Verify final video playback, audio, recipient access and that no credentials are visible. This check has not been performed.

## Submission and acknowledgment

- [ ] Confirm the actual course deadline, destination and packaging requirements with the team; these were not present in the reviewed task file.
- [ ] Build one approved documentation ZIP or top-level link containing guides/exports, reference/runbook, this QA pack, video link and repository/release links.
- [ ] Exclude `.git`, virtual environments, private caches, credentials, raw datasets and large model/video files. Use the documented storage/download links.
- [ ] Open the ZIP or top-level link as the intended recipient and verify its links/downloads; record a manifest/checksum for an actual ZIP.
- [ ] Submit the approved package/link and retain the timestamp and receipt.
- [ ] Verify stakeholder and mentor names/email addresses. Use the [unsent draft](HANDOFF_REQUESTS.md) only after authorization to send.
- [ ] Request approval/edits within 48-72 hours **of the actual send time**. No clock starts from creating this draft.
- [ ] Record acknowledgment, requested edits, their resolution and final acceptance.

| Event | Date / evidence |
| --- | --- |
| Draft prepared / refreshed | 2026-12-05 / 2026-12-06; this pack |
| Sent to stakeholder, mentor cc | Pending; not sent |
| Response deadline | Pending; calculate from actual send timestamp |
| Stakeholder acceptance | Pending |
| Final release/site/submission | Pending |
