# PanNuke: Developer How-To Guide

**Scope:** frozen HoVer-Net plus WCSP refinement, with the controlled Breast comparison as the reproducible reference.

[PDF guide](PanNuke_HowTo.pdf) · [HTML content](index.html) · [Saved-results check](smoke_report.json) · [Teammate handoff notes](HANDOFF.md)

## 1. What this pipeline does

HoVer-Net predicts nucleus outlines and cell-type probabilities. WCSP then chooses labels by minimizing costs. The primary goal is **higher biological mIoU than raw HoVer-Net TP argmax on the same patches**.

![PanNuke inference and refinement pipeline](assets/pipeline.svg)

- **Pixel WCSP:** one variable per pixel, six labels, confidence costs and spatial compatibility costs.
- **Hierarchy:** pixel and block variables at six scales; parent-child and same-level relationships. This is a separate experiment family.
- **Winning patch-wide model:** one variable per detected nucleus. Five biological labels, fixed outlines and background. Joint type-set costs couple nuclei within the current patch.
- **No neighboring patches at inference:** fit patches teach the prior; the optimization reads only the current patch. The winning model does not use the block hierarchy.

### Why Breast, Colon and Adrenal?

The team selected these high-support tissue groups to test whether WCSP benefits from organ-specific context. The [organ decision log](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/organ_wcsp/adrenal_gland/DECISIONS.md) identifies them as the three largest groups in the earlier **300-patch sample**. More examples make it more practical to fit priors and reserve development/test patches; this is a sampling rationale, not proof that the three are the largest groups in all of PanNuke or that their results generalize to every organ.

Each organ has its own fit data, prior and dev-selected settings. Do not pool the organs' development scores to choose one shared winner. Adrenal needed folds 1-3 because fold 2 alone would leave only 29 eligible test patches; using multiple folds of the same organ is different from mixing organs.

| Organ (test cohort) | mIoU: vote / organ type set | Gain vs voting and conclusion |
| --- | --- | --- |
| Breast: fold 2, 169 patches | 0.4344 / 0.4484 | +0.0141; ordinary 95% CI [0.0078, 0.0213]. Positive primary gain survives eight-family Holm correction. |
| Colon: fold 2, 106 patches | 0.4267 / 0.4286 | +0.0019; reported 95% CI [-0.0013, 0.0055]. Inconclusive; interval includes zero. |
| Adrenal gland: folds 1-3, 144 patches | 0.3404 / 0.3429 | +0.002545; 95% CI [-0.0052, 0.0111]. Inconclusive. |

These comparisons use voting to isolate the type-set objective. **Raw TP remains the main end-to-end baseline:** Breast improves from 0.432348 to 0.448441. Adrenal's raw TP is 0.344747, so its organ-tuned 0.342925 does not improve the raw point estimate (delta -0.001822; unadjusted 95% CI [-0.010344, 0.006650]). Do not equate a positive change over voting with improvement over HoVer-Net. The linked Colon summary does not provide its raw-TP score, so no raw-TP improvement claim is made here.

Sources: [team organ comparison](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/organ_wcsp/README.md), [Adrenal guide](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/organ_wcsp/adrenal_gland/README.md), and [Adrenal saved evaluation](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/organ_wcsp/adrenal_gland/evaluation.json). Colon is a team-reported result; its raw run folder was not yet published in this reviewed main snapshot. These other-organ runs were not independently recomputed for this guide. The runnable replay below remains Breast-specific.

### Labels and the baseline

| ID | Semantic label | Role |
| --- | --- | --- |
| 0 | Background | Pixels outside nuclei; retained in pixel predictions |
| 1 | Neoplastic | Biological nucleus type |
| 2 | Inflammatory | Biological nucleus type |
| 3 | Connective | Biological nucleus type |
| 4 | Dead | Biological nucleus type |
| 5 | Non-neoplastic epithelial | Biological nucleus type |

HoVer-Net already outputs six TP channels. We retained background in the pixel WCSP so non-nuclear tissue is not forced into a nucleus type. In nucleus-level WCSP, zero-mask pixels stay background; each detected nucleus selects from labels 1-5.

**Raw TP** means six-channel pixel argmax, not instance voting. **Fixed-mask vote** assigns one biological type to each predicted instance and is a secondary control: it isolates the extra effect of WCSP beyond making each nucleus internally consistent.

## 2. Quick start: inspect results without downloading data

A quick smoke check: Run from the repository root. The code and results are now on `main`; the earlier `organ-wcsp-breast` branch remains historical context.

```sh
git clone --branch main \
  https://github.com/urvib3/csci-401-capstone-histopathology.git
cd csci-401-capstone-histopathology
python3 -m venv .venv
.venv/bin/python -m pip install numpy
```

Run the committed checker from the repository root:

```sh
.venv/bin/python Project_Docs_D7/PanNuke/smoke_check.py
```

Expected output is JSON containing `"passed": true`, split counts 168/84/169, `saved_methods_checked: 23`, raw TP mIoU 0.432348 and Breast type-set mIoU 0.448441. It checks split/exclusion isolation, fit-prior IDs, source hashes, the frozen receipt, all saved pooled scores and three ordinary paired winner intervals. It does not download data, invoke HoVer-Net, tune, rerun test or modify experiment files.

To save a new verification record outside the experiment archive:

```sh
.venv/bin/python Project_Docs_D7/PanNuke/smoke_check.py \
  --output /tmp/pannuke-smoke-report.json
```

Use the current `main` branch: both this guide and its checker are committed. The NumPy-only saved-results check is the supported lightweight route; use the separate Python 3.12 setup below for inference and legacy tests.

## 3. Full inference environment and inputs

Use a **fresh clone** for this setup, not an existing environment you need to preserve. The inference code reads TIAToolbox source files at `.venv/lib/python3.12/site-packages/tiatoolbox/`; Python 3.12 and that environment location matter.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements.txt \
  tiatoolbox==2.1.2 numba pyyaml scipy matplotlib \
  scikit-image opencv-python-headless
.venv/bin/python experiments/pannuke_wcsp/organ_wcsp/breast/run_all.py --help
```

If `uv` is unavailable and Python 3.12 is installed:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt \
  tiatoolbox==2.1.2 numba pyyaml scipy matplotlib \
  scikit-image opencv-python-headless
```

These are setup recipes, not a fully locked cross-platform environment. The recorded run's exact package versions are in `experiments/pannuke_wcsp/organ_wcsp/breast/runtime.json`. Architecture hashes and the checkpoint hash must match the archived receipts for exact replay. Do not use the old temporary `/tmp/breast-pilot-runtime` path as a durable dependency.

### Data and checkpoint

Download the [official PanNuke fold 2 archive](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_2.zip) and the [official TIACentre checkpoint](https://huggingface.co/TIACentre/TIAToolbox_pretrained_weights/blob/main/hovernet_fast-pannuke.pth). The model file is approximately 151 MB and the fold archive approximately 659 MB; allow additional space for extracted caches, model packages and outputs. Do not assume the compressed sizes are the total disk requirement.

```sh
mkdir -p benchmarks/pannuke/data/cache/models
curl --fail --location --retry 3 \
  https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_2.zip \
  --output benchmarks/pannuke/data/fold_2.zip
curl --fail --location --retry 3 \
  https://huggingface.co/TIACentre/TIAToolbox_pretrained_weights/resolve/main/hovernet_fast-pannuke.pth \
  --output benchmarks/pannuke/data/cache/models/hovernet_fast-pannuke.pth
```

Verify before model loading:

```sh
.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
path = Path('benchmarks/pannuke/data/cache/models/hovernet_fast-pannuke.pth')
with path.open('rb') as handle:
    digest = hashlib.file_digest(handle, 'sha256').hexdigest()
assert digest == '789b2be8bdaf532627f584a009f83b3ba06e04c0e55c1635252ff12785ef57e8'
print('Checkpoint SHA256 verified')
PY
```

| Setting | Required meaning |
| --- | --- |
| `benchmarks/pannuke/data/fold_2.zip` | Complete archive containing `images.npy`, `masks.npy` and `types.npy`; retain original fold-2 indices |
| `.venv/` and Python 3.12 | Fixed TIAToolbox source paths used by the legacy model loader and watershed adapter |
| Checkpoint path above | Six-channel `hovernet_fast-pannuke` weights; verify the exact hash |
| `--gpu` | Apple MPS specifically; omit for CPU. It is not a CUDA selector |
| `B` / `REPLAY` below | Shell shortcuts for the archived and fresh replay directories; not application environment variables |
| Secrets / `.env` | No PanNuke API keys or application `.env` variables are required by these scripts |

The inference entry point uses four overlapping 256-input/164-output tiles, offsets (0,0), (0,92), (92,0), (92,92), and reflect padding 46. It averages overlapping predictions and runs watershed after full-patch NP/HV fusion. All 256x256 pixels are scored; this is not the early central-only benchmark.

## 4. Reconstruct the study safely in a fresh folder

**The archived Breast directory already contains frozen settings and evaluation. Do not delete them or run its dev/test stages in place.** Use this same-depth sibling directory to retain the relative import/data paths. This repeats the existing patch split for reproducibility; it is not a new unseen test.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import shutil
source = Path('experiments/pannuke_wcsp/organ_wcsp/breast')
target = source.with_name('breast_replay_local')
target.mkdir(exist_ok=False)
for path in source.glob('*.py'):
    shutil.copy2(path, target / path.name)
shutil.copy2(source / 'split.json', target / 'split.json')
(target / '.gitignore').write_text('*\n')
print(target)
PY
REPLAY=experiments/pannuke_wcsp/organ_wcsp/breast_replay_local
.venv/bin/python "$REPLAY/fetch_sources.py"
.venv/bin/python "$REPLAY/run_all.py" prepare
```

The helper downloads 16 historical source/config files pinned to commit `19e8df5`. The replay copy contains only code and the fixed split; no old frozen/test output is copied. Existing historical folders remain unchanged.

### Stage order

```sh
# CPU path; add --gpu to inference commands only for Apple MPS.
.venv/bin/python "$REPLAY/run_all.py" infer_dev
.venv/bin/python "$REPLAY/run_all.py" dev
# frozen.json now exists: settings are fixed before test inference/scoring.
.venv/bin/python "$REPLAY/run_all.py" infer_test
.venv/bin/python "$REPLAY/run_all.py" test
```

Read the new `evaluation.json`. Only if `pilot_passed` is true, reproduce the eight-family expansion:

```sh
.venv/bin/python "$REPLAY/run_all.py" all_dev
.venv/bin/python "$REPLAY/run_all.py" all_test
.venv/bin/python "$REPLAY/report.py"
.venv/bin/python "$REPLAY/validate.py"
```

Do not rerun a completed scoring stage. `dev` asserts no existing `frozen.json`; `test` asserts no existing `evaluation.json`. `all_dev`/`all_test` also protect archived stages and preserve pilot artifacts. A new attempt needs another clearly named fresh sibling folder, with its purpose recorded. Keep any changed protocol separate from this exact replay.

`report.py` and `validate.py` write reports in their own experiment directory. They are appropriate in the replay folder, not as read-only checks of the historical archive. Full validation requires the data archive, fit GT caches, dev/test predictions and historical references.

## 5. Experiment families and cost formulations

### Pixel and hierarchical WCSP

The flat model combines pixel confidence with a learned/biological compatibility table over 24 neighboring positions. The hierarchy uses six levels: 1x1 pixels, then 2x2, 4x4, 8x8, 16x16 and 32x32 regions. Its root is organizational, not a labeled WCSP variable.

V1 has pixel unaries; V2 adds block unaries from mean probabilities. Parent-child mismatch and four-connected same-level relationships couple the hierarchy. Blocks are **soft dominant-class variables**, not hard majority constraints. The tested code did not implement the earlier literal-majority interpretation.

Scale-specific tables blend learned adjacency evidence and the established biological reference. Smoothing keeps unseen pairs finite: rarity does not establish biological impossibility. The biological relationships are soft costs; do not describe all high-cost pairs as forbidden.

The four project rules motivate these compatibility costs: homophily, necrosis isolation, immune infiltration and stromal boundaries. They are research assumptions/preferences; a learned table is not itself proof of biological validity at every scale.

### Winning nucleus type-set WCSP

For nucleus `i`, sum its foreground TP probabilities over the fixed mask and normalize across the five biological types to obtain `q_i(k)`. The selected `mean` unary is `-log(max(q_i(k), 1e-12))`. Model probabilities express support; calibration has not been established.

For the set `S` of types used in the patch:

```text
E(y) = sum_i -log q_i(y_i) + 4 * C(S)
C(S) = -log prior_band(S)
       + sum over k in S of -log(max_i q_i(k))
```

The prior is fitted on Breast fit ground truth only, with nucleus-count bands initially at 8, 20 and 40. Low-support bands are merged until each has at least ten fit patches; the actual Breast supports were 14/72/62/20, so no merge was needed. Additive smoothing and shrinkage avoid zero-probability sets.

The exact type-set solver considers up to 31 nonempty sets. For each feasible set it minimizes summed unary costs while requiring every included type to have a distinct nucleus exemplar, using an assignment solver. It then chooses the lowest total cost across sets. If there are no detected nuclei, the output remains background. It is exact for this specified set objective, not a claim of globally optimal segmentation or correct biology.

Frozen winner: `mean_presence_evidence_4`. HoVer-Net weights, predicted masks and background remain fixed. This stage can relabel a nucleus but cannot recover missing nuclei, remove false detections or repair outlines.

### Earlier experiments: how we reached this model

| Stage | What it established | Where to continue reading |
| --- | --- | --- |
| Initial prediction inspection | Checked HoVer-Net labels/coordinates and explored nucleus clustering. These small examples were exploratory, not a full benchmark. | [PanNuke benchmark guide](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/benchmarks/pannuke/README.md) |
| Flat pixel WCSP and beta tuning | Compared confidence and biological/learned pair costs; early experiments scored a central 164x164 output. Do not compare their absolute scores directly with full-patch studies. | [D5 pixel experiment](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/pannuke_d5/README.md), [beta development sweep](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/pannuke_learned_table_beta_dev/README.md) |
| Full-patch hierarchy and constraints | Tested V1/V2 fidelity, scaling/siblings and coarse-to-fine decay. The controlled Breast retest is included in the eight-family table below. | [Hierarchy](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/hierarchy_20261109/README.md), [scaling/siblings](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/scaling_siblings_20261109/README.md), [decay](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/family_decay_20261117/README.md) |
| Nucleus and patch context | Held detected outlines fixed; tested pairwise nucleus costs, type counts, type sets and raw-TP components. The Breast type-set result is the primary supported gain. | [Nucleus experiments](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/instances_20261114/README.md), [presence/count objectives](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/presence_20261114/README.md) |
| Organ-specific and later follow-ups | Fit and tuned each organ separately; later Breast allowed-class sweeps reused the inspected test set and remain exploratory. | [Organ comparison](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/organ_wcsp/README.md), [follow-up patch report](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/pannuke_wcsp/bcss_cohesion_20261123/patch_comparisons/README.md) |

The table records the research progression, not a claim that every historical run used the same cohort, resolution or baseline. Preserve each archive's own split, settings and caveats. No additional experiments are needed to use this guide.

## 6. Protocol and verified Breast results

Fold 2, tissue label Breast; seed 20261122; exclude 1,235 previously used IDs. Eligible patches were split into **168 fit / 84 dev / 169 test** before metrics. Fit tables/priors on fit GT only. Tune on dev, freeze one winner per family, then score test once. Families 1-4 used a fixed 32-patch dev subset; families 5-8 used all 84 dev patches. Development selection maximizes pooled biological mIoU, choosing the declared simpler/weaker setting within 0.0001.

This was a gated study: type-set pilot outcomes determined whether the other families were expanded. The final multiplicity count includes all eight families; adaptive continuation is disclosed rather than called a completely independent preregistered eight-family trial.

| Method, same 169 test patches | Biological mIoU |
| --- | --- |
| Raw HoVer-Net TP | 0.432348 |
| Fixed-mask voting | 0.434374 |
| Earlier globally fitted type-set WCSP | 0.438396 |
| Breast type-set WCSP | **0.448441** |

| Comparison | Gain | Ordinary paired 95% CI |
| --- | --- | --- |
| Breast WCSP vs raw TP | +0.016093 | [0.009666, 0.022922] |
| Breast WCSP vs voting | +0.014067 | [0.007765, 0.021304] |
| Breast WCSP vs global model | +0.010045 | [0.004293, 0.016759] |

The ordinary intervals above are unadjusted, from 5,000 paired patch-bootstrap resamples. The **vs-voting** primary family comparison has Holm-adjusted `p = 0.003199` across eight families and a decision-compatible test-inverted interval [0.005140, 0.024989]. Do not attach that adjusted p-value to the raw-TP comparison or call the ordinary intervals simultaneous intervals.

| Family | Dev choices (summary) | Test mIoU | Matched control / gain |
| --- | --- | --- | --- |
| Pixel table | beta 0.05, 0.10, 0.15, 0.30, 0.50 | 0.432412 | Raw TP / +0.000064 |
| Hierarchy V1/V2 | Sibling/parent pairs; V2 block strength 0.1, 0.3, 1 | 0.432328 | Raw TP / -0.000021 |
| Scaling/siblings | Scaling on/off; none, Potts, biological; parent strength | 0.432258 | Tuned V2 / -0.000074 |
| Decay | Sibling factors 0.4, 0.6, 0.8; parent/sibling/fidelity/combined | 0.432305 | Constant V1 / -0.000023 |
| Nucleus pairwise | Unary, Potts/hybrid beta and optional area likelihood | 0.433482 | Voting / -0.000892 |
| Type counts | Count model/blend; unary; strength 0.25, 0.5, 1, 2, 4 | 0.430543 | Voting / -0.003831 |
| Type set | Presence/evidence; unary; strength 0.25, 0.5, 1, 2, 4 | **0.448441** | Voting / **+0.014067** |
| Raw TP components | Strength, component-size limit and confidence gate | 0.435567 | Raw TP / +0.003218 |

Only type-set WCSP showed a supported positive matched-control gain after the eight-family correction. Near-zero or uncertain gains do not establish equivalence. Optional area costs are unary likelihood terms, not a separate pairwise compatibility table.

![Eight-family gains against matched controls](assets/family_gains.png)

### Metric interpretation

Pool confusion counts across patches first. For each class, `IoU = TP / (TP + FP + FN)`. Biological mIoU averages fixed labels 1-5 and excludes background; a zero union has IoU 0. Dead nuclei are absent in Breast fit/dev/test, so Dead contributes 0 to the five-class mean. The winner's without-Dead mIoU is **0.560551**; do not compare that four-class score directly with the five-class baseline.

Against voting, the winner has 36 better / 18 worse / 115 tied patches. Against raw TP: 104 / 62 / 3. These are per-patch outcomes, not counts of corrected nuclei. A pooled gain does not imply every patch improved.

### Why some approaches helped and others did not

The selected Breast sibling-decay factor was 0.4: sibling weights at pixel/2/4/8/16/32-pixel levels were [0.3, 0.00768, 0.0192, 0.048, 0.12, 0.3], parent weights were 0.1 and block unaries were off. Pixel beta stayed fixed while region penalties decayed from coarse to fine. The tested hierarchy/decay settings did not show supported gains. Rescaling penalties changes their strength, not the label evidence or the fixed detector's errors. The nucleus/patch formulation can exploit class co-occurrence at the same unit being relabeled, which is a plausible reason it helps ambiguous types. These are interpretations, not an experimentally isolated causal explanation. Organ-specific fitting and tuning changed together; their separate contributions were not isolated.

## 7. Patch review and exploratory follow-ups

The following examples concern the **later allowed-class variant**, not the exact-set model producing the original 0.448441 result. Allowed-class constraints permit a set without requiring every permitted type to appear. These figures were selected from 78 reconstructed patches and are descriptive, not representative or a fresh independent evaluation.

![Selected correction, patch 100](assets/correction_0100.png)

Patch 100: false neoplastic labels change to epithelial, matching the annotation better. Read the labeled panels: previous Breast versus BCSS-style presence. Gold marks changes relative to previous Breast; it is not the Dead class.

![Selected failure, patch 81](assets/failure_0081.png)

Patch 81: a real epithelial nucleus changes to connective. Patch context can override correct local evidence; fixed outlines remain unchanged.

Published follow-up summary: expanded exact-set sweep 0.447948 and allowed-class variant 0.451867 versus previous Breast 0.448441. The 2,268 development candidates comprise 1,944 exact-set and 324 allowed-class candidates; two family winners were evaluated on the already-inspected test cohort. These follow-ups remain exploratory. The published figure README is available; complete local follow-up code/results are not all committed on main and are not a complete replay recipe.

## 8. File and output reference

Paths below are relative to `experiments/pannuke_wcsp/organ_wcsp/breast/` (or the fresh sibling for a replay).

| Path | Contents / reader |
| --- | --- |
| `split.json` | Fixed fit/dev/test IDs, tissue labels and exclusions; preserve membership |
| `protocol.json`, `expansion_protocol.json` | Pilot gate, split/selection policy, source hashes and development subset IDs |
| `source_manifest.json` | Historical-reference commit and hashes |
| `cache/gt_NNNN.npz` | GT `instances` (256x256 integer IDs) and `types` (ID-indexed labels, entry 0 background) |
| `cache/rgb_NNNN.npy` | Full uint8 RGB patch (256x256x3) |
| `cache/pred_NNNN.npz` | `p`: float32 256x256x6 TP probabilities; `instances`: int32 256x256 predicted IDs |
| `priors_and_tables.json` | Fit-only type-set prior, class frequency and pixel/hierarchy/nucleus tables |
| `development.json` | Every recorded dev candidate and selection metadata |
| `frozen.json` | Pilot and eight-family winners, control/global configurations and provenance |
| `inference_dev.json`, `inference_test.json` | Checkpoint/architecture hashes, patch IDs, padding, tile and postprocessing description |
| `all_confusions.npz` | Method-keyed arrays, each 169x6x6, rows GT / columns prediction |
| `evaluation.json` | Pooled/per-class scores, comparisons, bootstrap intervals and decisions |
| `per_patch.csv` | Columns: `image_index,method,biological_miou,without_dead` (long form) |
| `pilot_*` | Preserved pilot settings/results/confusions before expansion |
| `test_receipt.json`, `validation.json` | Frozen-test hash and original full validation evidence |
| `summary.png`, `figures/` | Plots generated from saved evaluation, not independent test evidence |

Caches, the fold archive and weights are excluded from normal Git storage. The compact saved result matrices are committed so metrics can be audited without raw data. `save_types=True` in the historical presence evaluator writes type arrays, but the Breast wrapper's ordinary report path does not promise a rendered prediction image for every patch.

## 9. Troubleshooting and extension

| Symptom | Check / action |
| --- | --- |
| Missing Breast folder | Update `main` to merge `addcd21` or later; do not substitute an older unrelated PanNuke script |
| `ModuleNotFoundError` | Invoke the intended `.venv/bin/python`; install the full inference dependencies or use NumPy-only read-only checks |
| Missing `tiatoolbox/.../hovernet.py` | Confirm Python 3.12, repo-root `.venv`, TIAToolbox 2.1.2 and installed source location |
| Checkpoint/hash mismatch | Verify path and SHA256; redownload correct weights instead of disabling assertions |
| Architecture hash mismatch | Compare `utils.py` and `hovernet.py` with `inference_dev.json`; record environment drift |
| `MPS` error / CUDA machine | Remove `--gpu` for CPU. Current flag is MPS-only; adding CUDA needs an explicit device-selection change and separate validation |
| Frozen/test assertion | This run is already scored. Use a fresh replay folder; never delete the archive's frozen/results files |
| Missing `cache/originals` | Run that fresh folder's `fetch_sources.py` before expansion |
| Missing `gt_*.npz` / `pred_*.npz` | Run prepare/inference in the correct fresh folder and stage order; full validator needs these caches |
| iCloud or temporary-path stalls | Work in a durable local clone and recreate the environment; old `/tmp` package/cache paths may have disappeared |
| Lower score after a change | Check same cohort, metric/classes, frozen config, inference hashes and matched control; lower energy does not guarantee higher IoU |

### Add a new objective or organ

1. Start a new same-depth experiment folder. Keep original objectives/configurations and completed tests immutable.
2. Reuse the existing objective modules instead of invoking historical scripts that hardcode old splits. `families.py` shows the adapters; `run_all.py` shows safe module wiring.
3. For a new family, add candidate construction/dispatch and an explicit matched control in the new adapter. Preserve the `config`, `bio_miou` and `simplicity` selection contract; extend reporting accordingly.
4. Fit only on fit labels, select on dev, write the frozen config, then evaluate once. Check zero-strength identity where applicable, foreground-mask invariance for nucleus relabeling and energy behavior.
5. For another organ, construct and save its own fit/dev/test split and priors; do not choose shared settings using a pooled-organ score. Require at least 60 test patches for this protocol and record any fixed dev subset.
6. Add meaningful checks for the new behavior and report failures as well as gains. Do not tune repeatedly against the published 169-patch Breast test set and call the next result independent confirmation.

### Limits and next steps

- Patient/slide independence and the pretrained checkpoint's exposure to fold 2 are unverified. This is a patch-disjoint WCSP study, not a new patient-held-out HoVer-Net training benchmark.
- Small dev support, absent Dead nuclei and mixed-organ priors changing alongside tuning limit inference about generalization.
- The patch model relabels existing detections only. Outline errors, false detections and missed nuclei remain.
- Some historical full-patch comparisons were later found to overlap earlier development IDs; use their reports as exploratory context, not the primary independent evidence.
- Colon and Adrenal work belongs to separate teammates/runs. Their results and source limitations are summarized in section 1; the verified replay recipe and saved-results check remain Breast-specific. The root overview links the published organ results; the Colon archive remains a separate draft PR until merged.
- Complete the paused follow-up provenance/cache recovery and any independent cross-fold confirmation as separately authorized work. This guide does not resume them or claim fold 3 is complete.

## 10. Verification, handoff and sources

### Which checks need data?

| Check | Inputs needed | What a pass establishes |
| --- | --- | --- |
| `Project_Docs_D7/PanNuke/smoke_check.py` | NumPy and committed Breast result files; no probability cache | Saved metrics, split/provenance checks and reported intervals can be recounted |
| Selected D5 synthetic unit tests below | NumPy and Numba; no downloaded data or model | Basic probability, metric and pixel-solver behavior on small synthetic inputs |
| Full D5 `unittest discover` | Full legacy setup and original D5 caches/predictions | Includes archive-dependent checks; not a clean-clone smoke command |

After installing the inference/test dependencies in section 3, run only the nine explicit dataset-free D5 tests from the repository root:

```sh
PYTHONPATH=experiments/pannuke_wcsp/pannuke_d5 .venv/bin/python -m unittest -v \
  test_experiment.ExperimentTests.test_probabilities \
  test_experiment.ExperimentTests.test_crop_overlap \
  test_experiment.ExperimentTests.test_edge_counts \
  test_experiment.ExperimentTests.test_tables \
  test_experiment.ExperimentTests.test_beta_zero_and_energy \
  test_experiment.ExperimentTests.test_round_limit_status \
  test_experiment.ExperimentTests.test_fixed_pooled_metrics \
  test_experiment.ExperimentTests.test_bootstrap_reproducibility \
  test_experiment.ExperimentTests.test_probability_unary
```

**Legacy cache limitation (QA-02):** `pannuke_d5/test_experiment.py::test_real_outputs` loads `cache/tp_NNNN.npz` and `predictions/patch_NNNN.npz` for each patch in the original D5 `results.json`. A clean clone lacks the probability cache; QA encountered missing `tp_2324.npz`. The Breast wrapper's full-patch cache is a different artifact and must not be substituted. No complete, checksum-verified original D5 cache recovery bundle is currently supplied. Full real-output verification therefore remains unavailable from a clean clone. Obtain the exact original artifacts and provenance from the archive owner before running it; do not fabricate caches, delete results or rerun a protected experiment to make a test pass.

The other legacy real-data checks can skip portions when their inputs are absent. A passing discovery run alone is not evidence that all real-image checks executed. The explicit synthetic command above excludes those methods without changing or hiding the archived tests. It does not run HoVer-Net or verify real-image outputs.

Independent QA on 5-6 December verified the documented fresh setup, model-source hashes and channel mapping, and reproduced all 23 Breast saved scores and intervals. The current shared `tests/` suite passed 121 tests after the solver instrumentation fix; this is separate from the legacy D5 cache-dependent suite. See the [dated QA follow-up](../QA_Handoff/QA_FOLLOWUP_2026-12-06.md). Full model inference was not repeated for this documentation update.

**Checked for this guide:** wrapper help, split/exclusions, fit-prior membership, source hashes and frozen receipt, all 23 saved method scores, eight selected configurations and three winner confidence intervals. See `smoke_report.json`. The same read-only check was also run against the isolated merged-main checkout.

**Not newly verified:** fresh environment installation, download bytes/model execution, full data/cache reconstruction, full legacy `validate.py`, website deployment or another person's independent setup. The archived `validation.json` records the original stronger audit; it is not a new check performed for this guide. The later independent setup and saved-result verification are linked above; fresh inference and full legacy cache validation remain outside that evidence.

[Handoff notes](HANDOFF.md) give the website owner integration instructions and the QA owner the exact checks and remaining issues. No credentials, application database, API service or PanNuke-specific `.env` are needed here. Public site integration and deployment belong to the website component; existing D7 pages are unchanged.

Sources and provenance:

- Primary code and results: `experiments/pannuke_wcsp/organ_wcsp/breast/` on `main`, merge `addcd21`; `evaluation.json`, `frozen.json`, `split.json`, `runtime.json` and inference/test receipts.
- Objective: `presence_20261114/run.py`; nucleus pooling/masks: `instances_20261114/run.py`; full-patch inference: `instances_20261114/prepare.py`; legacy architecture loader: `pannuke_d5/run.py`.
- Pixel/hierarchy/scaling/decay: their named experiment folders and Breast `families.py`; historical comparison sources pinned to `19e8df5` by `fetch_sources.py`.
- Later examples: `bcss_cohesion_20261123/patch_comparisons/README.md` and `examples.json` (selected follow-up illustrations).
- [Official PanNuke dataset, license and citations](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/): research use, CC BY-NC-SA 4.0; follow its usage and citation requirements. The custom Breast split is not the paper's canonical three-fold training protocol.
- [TIAToolbox v2.1.2 model metadata](https://raw.githubusercontent.com/TissueImageAnalytics/tiatoolbox/v2.1.2/tiatoolbox/data/pretrained_model.yaml): six-channel type mapping and 256-input/164-output architecture.
- [Official checkpoint metadata/download](https://huggingface.co/TIACentre/TIAToolbox_pretrained_weights/blob/main/hovernet_fast-pannuke.pth): published file hash matches the project's required SHA256.
