# histo-wcsp

AI methods for histopathology: labeling tissue regions (tumor, stroma, healthy, ...)
using Weighted Constraint Satisfaction Problems (WCSP) and related combinatorial
optimization techniques.

**Deliverable 7 handoff:** see the [team task list and Aakanksha's completion status](Project_Docs_D7/tasks.md#aakankshas-qa-and-handoff-status--6-december-2026) and the [QA/handoff pack](Project_Docs_D7/QA_Handoff/README.md) for finished documents, verification evidence, findings and pending owner actions. Read the [website documentation hub](https://urvib3.github.io/csci-401-capstone-histopathology/site/), [architecture reference](Project_Docs_D7/Architecture/README.md) and [operations runbook](Project_Docs_D7/Architecture/RUNBOOK.md).

## Layout

- `deliverables/` - deliverable write-ups only (`deliverable_3.md`, `deliverable_4.md`, `deliverable_5.md`, `deliverable_6.md`).
- `wcsp/` - the pixel-level WCSP package: problem building (unary, pairwise b table, neighbors),
  solvers (argmax, ICM, 100/56/100 blocks, toulbar2), BCSS data/U-Net wrappers, evaluation, CLI.
- `experiments/` - code, configs and results behind the deliverables:
  - `bcss_wcsp/` - BCSS U-Net + WCSP experiments (configs, b tables, sweeps, SLURM scripts, figures).
  - `pannuke_wcsp/` - PanNuke WCSP experiments, including [D4 checks](experiments/pannuke_wcsp/pannuke_d4/) and the [D5 learned-table evaluation](experiments/pannuke_wcsp/pannuke_d5/).
  - Latest PanNuke update: [organ-specific presentation and results](experiments/pannuke_wcsp/README.md). Eight Breast-only WCSP families evaluated; type-set WCSP reaches **0.44844 biological mIoU**, versus **0.43840** for the previous global model on the same 169 Breast test patches. [Adrenal results](experiments/pannuke_wcsp/organ_wcsp/adrenal_gland/README.md) are available; the original Colon archive is published in [draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3), awaiting main integration. See the [teammate review](experiments/pannuke_wcsp/TEAM_UPDATE_20261122.md).
  - Earlier PanNuke experiments remain available, including the [learned-table beta sweep](experiments/pannuke_wcsp/pannuke_learned_table_beta_dev/).
- BCSS overnight experiments (full 512 output, pairwise training loss, sparse distant relations, hybrid solvers): [runbook](experiments/bcss_wcsp/TONIGHT.md).
- `benchmarks/` - classifier baselines on PanNuke and BCSS (Deliverable 3), plus the BCSS
  loader package `benchmarks/bcss/loader` (dataset, classes, grid, stats, metrics).
- `sample_problems/` - warm-up problems cast as WCSPs and solved with Toulbar2.
- `scripts/` - dataset download and inspection.
- `models/bcss_fullres_unet/` - [trained full-resolution U-Net checkpoint](models/bcss_fullres_unet/README.md),
  stored with Git LFS, with download, checksum and loading instructions.
- `tests/` - `python3 -m pytest tests` (runs without the dataset).
- `docs/design/` - design docs: [segmentation + WCSP pipeline](docs/design/segmentation-wcsp-pipeline.md)
  (proposed) and [segmentation algorithm reference](docs/design/segmentation-algorithms.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the trained BCSS full-resolution model, install Git LFS and run
`git lfs pull --include="models/bcss_fullres_unet/best.pt" --exclude=""`.
See the [model documentation](models/bcss_fullres_unet/README.md) for inference
dependencies and restoring the checkpoint path used by existing experiments.

## BCSS dataset

We use the Kaggle release of BCSS
([whats2000/breast-cancer-semantic-segmentation-bcss](https://www.kaggle.com/datasets/whats2000/breast-cancer-semantic-segmentation-bcss),
CC0, ~8.3 GB), tiled from the 151 annotated TCGA-BRCA ROIs of
[PathologyDataScience/BCSS](https://github.com/PathologyDataScience/BCSS).
Cite Amgad et al., *Bioinformatics* 2019, doi:10.1093/bioinformatics/btz083.

```bash
python3 scripts/download_bcss.py   # no Kaggle login needed; -> data/bcss (or set $BCSS_ROOT)
python3 scripts/inspect_bcss.py --variant 512 --coarse --stitch
```

| Variant | Splits (tiles) | Mask labels | Split unit |
| --- | --- | --- | --- |
| `224` (`BCSS/`) | train 30760, val 5429, test 4021 (**test has no masks**) | 0 other, 1 tumor, 2 stroma | random per tile: all 151 ROIs appear in every split |
| `512` (`BCSS_512/`) | train 6000, val 2768 | 22 original BCSS codes | by hospital: val holds out TCGA sites OL, LL, E2, EW, GM, S3 (106 / 45 ROIs) |

The 512 variant is the cleaner benchmark: full labels and no ROI leakage
between train and val. Mask code 0 (`outside_roi`) and 7 (`exclude`) are
"don't care" and map to `IGNORE_INDEX` (255) under the provided LUTs. In the
224 variant, label 0 also absorbs `outside_roi`, so background is scored as
"other" there.

Tile names encode `<slide>_xmin<x>_ymin<y>` (one of 151 annotated ROIs) and
the tile's `(row, col)` offset in that ROI, so `stitch_roi` can rebuild ROIs
up to ~9200 x 9200 px for region-level WCSPs.

```python
from benchmarks.bcss.loader import BCSSDataset, CellGrid, coarse_lut

lut, names = coarse_lut()        # 22 codes -> tumor/stroma/inflammatory/necrosis/other
data = BCSSDataset(variant="512", split="train", lut=lut)
sample = data[0]                 # .image (512,512,3) uint8, .mask (512,512), .info

grid = CellGrid(512, 512, cell_size=16)          # 32 x 32 lattice = 1024 variables
truth = grid.majority_labels(sample.mask, len(names))
edges = grid.edges(connectivity=4)               # scopes for binary cost functions

image, mask = data.stitch_roi(sample.info.roi_id)  # reassemble a whole ROI
```

Primitives for building a WCSP:

- `benchmarks.bcss.loader.grid.CellGrid` - cells as variables, lattice edges, per-cell label
  histograms / majority labels, pooling of per-pixel class probabilities,
  and upsampling a cell labeling back to pixels.
- `benchmarks.bcss.loader.grid.unary_costs_from_probabilities`, `to_integer_costs` - `-log p`
  unary tables and integer scaling for Toulbar2.
- `benchmarks.bcss.loader.stats` - class pixel counts and neighbor class co-occurrence, with
  `negative_log_costs` to turn either into cost tables.
- `benchmarks.bcss.loader.metrics` - confusion matrix, pixel accuracy, per-class IoU / Dice,
  ignoring don't-care pixels.
- `benchmarks.bcss.loader.torch_data` - optional PyTorch `Dataset`/`DataLoader` adapter.
