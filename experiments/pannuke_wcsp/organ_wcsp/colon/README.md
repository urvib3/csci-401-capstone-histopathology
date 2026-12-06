| Family | Colon mIoU | Control mIoU | Gain (pp) | 95% CI (pp) | Holm p | Works | Beats global (95% CI) |
|---|---:|---:|---:|---|---:|---|---|
| pixel | 0.42633 | 0.42598 | +0.035 | [-0.020, +0.099] | 1.0000 | No | No clear gain |
| hierarchy | 0.42609 | 0.42598 | +0.011 | [+0.003, +0.019] | 0.0800 | No | No clear gain |
| scaling | 0.42604 | 0.42603 | +0.001 | [-0.008, +0.011] | 1.0000 | No | No clear gain |
| decay | 0.42607 | 0.42603 | +0.004 | [-0.005, +0.013] | 1.0000 | No | No clear gain |
| nucleus | 0.42712 | 0.42669 | +0.044 | [-0.349, +0.420] | 1.0000 | No | No clear gain |
| count | 0.42586 | 0.42669 | -0.083 | [-0.365, +0.194] | 1.0000 | No | No clear gain |
| presence | 0.42862 | 0.42669 | +0.193 | [-0.130, +0.549] | 1.0000 | No | No clear gain |
| component | 0.42775 | 0.42598 | +0.177 | [-0.045, +0.402] | 0.8972 | No | No clear gain |

# Colon-only PanNuke WCSP

All eight families were fit on 105 Colon patches, tuned on development data, frozen, and evaluated on 106 test patches. The 1,235 historical IDs were excluded. Split rounding uses floor for fit and dev and assigns the remainder to test.

![Gain by family](summary.png)

## Reproduce

From the repository root, with the existing Python 3.12 environment and Fold 2 archive/checkpoint at the documented standard paths.

```sh
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py prepare
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py dev
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py test
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py report
```

The wrapper imports the existing objectives and solvers. All eight families use all 52 dev patches. An initial 12-patch timing pilot for hierarchy families was superseded by full development before test. Every dev row and its patch IDs are saved. Development-selected combined decay is evaluated before freezing. The global comparison retains original fitted artifacts. All methods use the same full 256×256 fused predictions, including the pixel family whose earlier experiment scored a central crop.

## Evaluation

5000 paired patch draws, seed 20261122. Two-sided centered-bootstrap p-values; Holm step-down across eight matched-control comparisons. Percentile 95% CIs and Bonferroni 99.375% marginal intervals for simultaneous 95% family coverage. User approved this clarification before test.

Positive gain and Holm-adjusted p<0.05. Also explicitly report whether conservative simultaneous interval is above zero.

Global comparisons are exploratory and unadjusted. Per-class IoUs include background as index 0, then Neoplastic, Inflammatory, Connective, Dead, and Non-neoplastic epithelial. Zero-union classes receive zero IoU, matching the originals. The fixed five-class mean and mean excluding Dead are both supplied. Wins/losses/ties use per-patch biological mIoU and tolerance 1e-12.

## Runtime and caveats

Recorded test solver time across named methods is 68.8 seconds; reused identical configurations may appear under multiple method names. Inference took 584.6 seconds across dev and test on cpu. Per-method timings and local-optimum audits are in evaluation.json.

Patient/slide independence and independence from pretrained HoVer-Net training remain unverified. The development sample contains only 52 patches. Rare or absent cell types affect the fixed five-class mean. Pixel methods can change boundaries; instance methods retain detected masks. These are different hypothesis classes and are interpreted against their matched controls.

The downloaded tiatoolbox package supplies the official model architecture and watershed source. Inference follows instances_20261114/prepare.py with four overlapping tiles and reflect padding 46. Exact checkpoint and architecture hashes and the backend are recorded in inference.json. Cache and data files are excluded from Git.

## Interpretation of this run

No family meets the approved positive-gain and Holm-adjusted p < 0.05 criterion. Type-set WCSP has the largest observed matched-control gain among Colon-selected winners, +0.193 percentage points. Its ordinary 95% interval spans −0.130 to +0.549 percentage points. No Colon-selected winner has a positive 95% lower bound against its global configuration.

There are zero annotated Dead nuclei in all three splits. Under the inherited zero-union convention, Dead IoU is zero, and five-class biological mIoU has a ceiling of 0.80 on this cohort. The four-class result excluding Dead is therefore particularly relevant. The GT nucleus totals are recorded in `verification.json` in the order Neoplastic, Inflammatory, Connective, Dead, Non-neoplastic epithelial.

The confidence intervals use bootstrap percentiles, while the two-sided bootstrap tests use the centered distribution. These procedures are not exact inverses for asymmetric distributions. The hierarchy's Bonferroni percentile interval is positive, but its Holm-adjusted centered-bootstrap p-value is 0.0800. The approved p-value rule determines the “Works” column. Both uncertainty outputs are retained so this distinction is visible.

The selected nucleus, count, and type-set methods use `log_mean` unaries. Their comparisons with voting include the change of unary as well as the added constraint. The original global nucleus configuration scored 0.42990 mIoU, above the Colon-tuned nucleus winner's 0.42712. Tissue-specific development selection did not establish an improvement over global settings on this test.

## Environment and inputs

The pasted setup command was corrupted. The run used Python 3.12.8, the repository requirements plus NumPy/SciPy/Numba, Matplotlib, OpenCV, scikit-image and PyYAML, and the official tiatoolbox source package. Exact installed versions are in `environment.json`. Inference ran on CPU. An independent CPU repeat for one development patch reproduced its probability tensor and nucleus masks exactly. Both official architecture source hashes match the earlier experiment.

To reconstruct the installed package set from the repository root, use the recorded versions. Installing the package list with `--no-deps` preserves the intentionally minimal tiatoolbox installation used for extracting its official architecture and watershed definitions.

```sh
uv venv --python 3.12 .venv
.venv/bin/python - <<'PY'
import json
from pathlib import Path
folder = Path('experiments/pannuke_wcsp/organ_wcsp/colon')
(folder / 'cache').mkdir(exist_ok=True)
packages = json.loads((folder / 'environment.json').read_text())['packages']
(folder / 'cache/requirements.txt').write_text('\n'.join(packages) + '\n')
PY
uv pip install --python .venv/bin/python --no-deps -r experiments/pannuke_wcsp/organ_wcsp/colon/cache/requirements.txt
```

The Fold 2 archive is `benchmarks/pannuke/data/fold_2.zip`. The checkpoint is `benchmarks/pannuke/data/cache/models/hovernet_fast-pannuke.pth`, SHA256 `789b2be8bdaf532627f584a009f83b3ba06e04c0e55c1635252ff12785ef57e8`. The run reused verified local inputs. Download Fold 2 from <https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_2.zip> if needed. Data, weights, probability caches and cached confusion matrices are excluded from the commit.

The final development table contains 252 configurations, all evaluated on 52 patches. Their recorded solver times total 217.4 seconds. Dev and test inference total 584.6 seconds. Timings exclude some loading, fitting and reporting overhead. The earlier 12-patch timing pilot was superseded before the frozen test, and its local files remain only in the ignored cache.

`split.json`, `priors_and_tables.json`, `development.json`, `frozen.json`, `evaluation.json`, `per_patch.csv` and `summary.png` record the requested protocol and results. `protocol.json`, `inference.json`, `environment.json` and `verification.json` provide provenance and checks. The final wrapper hash is stored in `frozen.json`, and the frozen configuration hash is stored in `evaluation.json`.
