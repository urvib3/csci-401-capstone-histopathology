# December 6, 2026 scratch handoff

The three uncompressed tar archives are stored in
`/scratch2/rnene/handoff_20261206/`. Each preserves its source directory under
`data/`. The archives remain on scratch and are not included in Git.

| Archive | Size (bytes) |
|---|---:|
| `fullres_multiscale_val_20261115.tar` | 9,390,366,720 |
| `fullres_followup_val_20261129.tar` | 1,744,076,800 |
| `fullres_corrections_20261122.tar` | 1,227,683,840 |

[SHA256SUMS](SHA256SUMS) records the archive checksums. Verify the archives
in their scratch directory with:

```bash
cd /scratch2/rnene/handoff_20261206
sha256sum -c SHA256SUMS
```

The published follow-up cache protocol is
`data/fullres_followup_val_20261129/protocol.json`, SHA256
`0ec5cd1f5653fbcda31e496d65b1338fa7537c967f661c2910252ca99b693b8d`.
The multiscale validation `inputs/` directory contains 3,229 NPZ inputs and
4,028 JSON files (7,257 regular files total).

The [handoff script](../../create_handoff_20261206.sh) verifies that protocol
hash and the NPZ count before creating archives. It refuses to overwrite
existing archives or checksums and does not change source contents.

For the completed development and validation evidence, see the
[November 29 results](../../experiments/bcss_wcsp/results/full512_20261129/README.md).

To commit and push the completed results, model, handoff script, and checksum
record together, run from the repository root:

```bash
bash experiments/bcss_wcsp/slurm/publish_followup.sh
```

This publishes the repository files and Git LFS checkpoint. The three tar
archives stay in their scratch directory.
