# BCSS full-resolution results for the presentation

One frozen full-512 U-Net; development: 185 tiles / 14 ROIs; validation: 4,028 tiles / 45 ROIs, of which 3,229 are scored and 799 wholly ignored. Scores are pooled mIoU.

| Method | Dev | Full validation |
|---|---:|---:|
| U-Net | 0.652414 | 0.670665 |
| Pixel WCSP, uncapped | 0.654691 | 0.672414 |
| Multiscale WCSP, uncapped | 0.657038 | 0.673851 |
| Presence + multiscale, gamma=4000 | 0.664791 | 0.676341 |
| Connected-region moves, mu=0 | 0.667026 | 0.678947 |

Exported 2026-11-30T10:58:48.942124+00:00. Completion: **40/40 dev settings; 4/4 validation arms**. Pending entries are not accuracy estimates.

![Development and validation gains](comparison.png)

## Full-validation checks

Paired 95% intervals resample the 45 tissue ROIs (2,000 draws, seed 0). Gains are mIoU differences. The presence control is uncapped multiscale WCSP (mu=1); the region-move control is uncapped pixel WCSP (mu=0).

| Candidate | Gain over U-Net | Gain over matched control | 95% interval vs control |
|---|---:|---:|---|
| Presence + multiscale, gamma=4000 | +0.005676 | +0.002490 | [+0.000785, +0.004089] |
| Connected-region moves, mu=0 | +0.008282 | +0.006533 | [+0.002377, +0.010276] |

| Method | Mean hierarchy rounds | Mean ICM sweeps/tile | Mean solver seconds/tile |
|---|---:|---:|---:|
| Pixel WCSP, uncapped | 1.94 | 74.4 | 109.2 |
| Multiscale WCSP, uncapped | 6.23 | 196.7 | 348.4 |
| Presence + multiscale, gamma=4000 | 5.93 | 181.9 | 327.5 |
| Connected-region moves, mu=0 | 3.55 | 94.4 | 157.4 |

ICM sweep counts include pixel-block and coarse-grid calls. Hierarchy-round totals include cleanup after accepted region moves. These are actual recorded counts; no iteration limit is inferred from elapsed time.

| Full-validation method | Tumor | Inflammatory | Stroma | Necrosis | Other |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.8126 | 0.6310 | 0.7237 | 0.6998 | 0.4863 |
| Pixel WCSP, uncapped | 0.8136 | 0.6325 | 0.7246 | 0.7023 | 0.4890 |
| Multiscale WCSP, uncapped | 0.8146 | 0.6340 | 0.7257 | 0.7044 | 0.4906 |
| Presence + multiscale, gamma=4000 | 0.8150 | 0.6350 | 0.7261 | 0.7116 | 0.4940 |
| Connected-region moves, mu=0 | 0.8175 | 0.6345 | 0.7290 | 0.7137 | 0.4999 |

## Complete development study

Each row below selects the best completed setting within that family on the same 185 dev tiles. Intervals resample 14 ROIs and are not adjusted for selecting settings or testing multiple families. These are development comparisons, not extra validation runs.

| Family | Best dev setting | mIoU | Gain vs matched control | 95% interval |
|---|---|---:|---:|---|
| Temperature | `temp4_mu1` | 0.658183 | +0.001144 | [+0.000158, +0.002339] |
| Block fidelity | `blockalpha0_mu1` | 0.658301 | +0.001262 | [-0.000969, +0.003266] |
| Class presence | `presence4000_mu1` | 0.664791 | +0.007752 | [+0.003623, +0.012651] |
| Region moves | `regions_components_mu0` | 0.667026 | +0.012335 | [+0.002673, +0.022119] |
| Stain-aware boundaries | `hedcontrast1_mu1` | 0.656998 | -0.000040 | [-0.000326, +0.000151] |
| Added appearance evidence | `appearance1_mu1` | 0.658791 | +0.001753 | [-0.002153, +0.005347] |
| Appearance alone | `appearance_only` | 0.266126 | -0.388565 | [-0.503718, -0.256689] |

At lambda=8, mu=1, extending the historical four outer rounds to stationarity changed dev mIoU from 0.656822 to 0.657038. The fully uncapped grid's best dev setting was lambda=16, mu=2, at 0.657713.

The separate 17-treatment lambda/mu and convergence study is preserved in the [optimization snapshot](../full512_20261123/expanded_dev.json). The original 18-treatment ICM/Toulbar2/hybrid mu sweep is in `original_mu_sweep.json`. The independent appearance classifier is much weaker by itself; its small combined gain has an interval including zero.


## Method and interpretation

The pipeline is full-resolution U-Net probabilities → a pixel/coarse-grid WCSP → final pixel labels. Pixel WCSP smooths nearby labels; the hierarchy adds 4/8/16-pixel blocks. Mu penalizes disagreement between a child and its parent, scaled by child area; it is not an exponential decay factor. Presence chooses an allowed tissue-class set using frozen training-derived priors before spatial solving. Region moves propose one label for a whole connected prediction region, accept only energy-lowering changes, and then relax pixels and coarse labels again.

All settings were selected on development data before the new validation runs. This validation cohort was previously inspected; the follow-up is exploratory confirmation, not a new unseen test set. No additional settings are selected using these validation scores.

The new controls remove all iteration caps. Their results can differ from the historical four-round full-validation result (0.673607), which remains preserved in the November 23 snapshot. A zero-improvement single-variable audit establishes local stationarity, not global optimality. Region moves use at most two passes over the 32 largest eligible connected regions (at least 64 pixels).

## Qualitative examples

![Region moves: development improvement and failure](../../../../deliverables/figures_20261123/bcss_full512_region_examples.png)

These are the median improvement and median failure among development tiles with a score change versus pixel WCSP, selected after inspecting the dev results. Green edits fix errors, red edits break correct labels, and orange edits remain wrong. These illustrate behavior; they are not independent validation examples.

Files: `corrections_dev.json` (all 40 dev settings, with incomplete settings explicitly withheld), `validation.json` (four fixed arms, per-class metrics, actual iteration counts and ROI-bootstrap intervals), the two frozen protocols, `runtime.json` (exact source hashes), `original_mu_sweep.json` (the original 18 ICM/Toulbar2/hybrid results), and `validation_confusions.npz` (completed per-tile matrices and IDs). The [November 23 folder](../full512_20261123/README.md) retains the expanded 17-treatment study, original full-validation result, fit-only priors/appearance parameters, and qualitative examples. `scores.csv`, `comparison.png` and `comparison.pdf` are ready to use in slides.

Reproduce: build `frozen_runtime.py`, verify the runtime, then use the follow-up SLURM scripts. Recover the same cached validation inputs from the original cache identified by its protocol hashes; the validation probability maps and raw image data are not included. The 185 dev inputs are shared with Git LFS. The checkpoint is at `models/bcss_fullres_unet/best.pt`, also using Git LFS.

The final report job exports these files automatically. Publish the finished bundle with `bash experiments/bcss_wcsp/slurm/publish_followup.sh` from an ordinary terminal with Git LFS and GitHub authentication. That helper refuses to commit until all 40 dev settings and all four validation arms are complete; a partial batch never receives full-population metrics.
