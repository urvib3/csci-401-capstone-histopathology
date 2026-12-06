# QA evidence, 5 December 2026

The [QA report](../../QA_REPORT.md) interprets these records. Numbered command JSON files contain the exact command, timestamp, duration, exit code and adjacent log name. Standalone inventories describe their own scope. Personal home/temp paths are replaced with placeholders; result numbers and failures are preserved.

| Records | Scope |
| --- | --- |
| `00` | Reviewed commit, platform, original environment and available model/data inventory |
| `01`–`04` | Fresh PanNuke environment, NumPy-only smoke and full dependency installation |
| `05`, `05b` | Independent BCSS saved-result checker: initial QA-script schema error, then corrected passing rerun |
| `06`, `06b` | Local link inventory and remote access: initial system-Python CA issue, then verified system-curl success |
| `07`–`10` | PanNuke help, existing tests, dependency check and shared CLI help |
| `11`–`13` | Legacy PanNuke pixel, hierarchy and scaling tests |
| `14`, `20` | Earlier and final environment probes; architecture hashes and TP mapping |
| `15` | Visual review of all 13 PanNuke PDF pages |
| `16`–`19`, `21`, `23` | Separate BCSS pinned environment, repeated existing tests, dependency check, installed versions and CLI help |
| `22` | Original Colon archive integrity inventory; no new inference/score/CI recomputation |
| `24` | User-authorized Colon branch publication and draft PR receipt |
| `25` | Final QA-pack link/syntax/preservation checks |

An exit code of 1 in the retained failing test logs is intentional evidence of an unresolved finding. No output was changed to make a failing check appear to pass. The initial `05`/`06` failures are tooling issues explained in the report, not attributed to the experiment owners.

The final file manifest excludes itself and the final-verification receipt to avoid recursive hashes. It includes every other QA-pack file and the current navigation documents. Its `reviewed_sources` hashes describe artifacts at `source_commit`, not later edits to the live task list; use that commit when checking those historical hashes. Logs prove what ran within their stated scope; they do not establish patient independence, stakeholder access or final approval.
