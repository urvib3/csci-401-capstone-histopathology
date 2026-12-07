# BCSS: Developer How-To Guide

**Scope:** a U-Net labels breast-tissue regions pixel by pixel; a weighted constraint satisfaction problem (WCSP) then corrects those labels. This guide covers setup, data, commands, outputs, methods, results, limits, troubleshooting and how to extend the BCSS pipeline.

[PDF guide](BCSS_HowTo.pdf) · [HTML content](index.html) · [Smoke-check record](smoke_report.json) · [Verification record](verification.json) · [Teammate handoff notes](HANDOFF.md)

## 1. What this pipeline does

The input is a 512 x 512 pixel tile of an H&E-stained breast-cancer slide from the BCSS dataset. The U-Net gives every pixel five class probabilities. The WCSP makes every pixel a variable with five possible labels and searches for a labeling with low total cost. The goal is **higher mean intersection-over-union (mIoU) than the U-Net's own most-likely label (argmax) on the same tiles**.

![BCSS pipeline: tile, U-Net probabilities, WCSP labels, ground truth](assets/pipeline.png)

The figure shows the earlier protocol, which scores the central 256 x 256 pixels. The later full-resolution protocol scores all 512 x 512 pixels.

| Stage | What it does | Code |
| --- | --- | --- |
| Data | Loads 512 px tiles and masks; splits them into fit, dev and val | `benchmarks/bcss/loader/`, `wcsp/data/bcss.py` |
| Classifier | U-Net probabilities, cached once per split | `wcsp/classifiers/`, `python -m wcsp predict` |
| Problem | Unary costs from probabilities, pairwise costs from a class-pair table | `wcsp/model/` |
| Solver | Lowers the total cost, starting from the U-Net labels | `wcsp/solve/`, `python -m wcsp solve` |
| Scoring | Pooled mIoU, per-class scores, paired bootstrap over tissue regions | `wcsp/evaluate/`, `python -m wcsp summarize` |

### Labels

| WCSP ID | WCSP name | BCSS class | Note |
| --- | --- | --- | --- |
| 0 | neoplastic | Tumor | |
| 1 | inflammatory | Inflammatory | |
| 2 | connective | Stroma | |
| 3 | dead | Necrosis | |
| 4 | healthy | Other | Fat, vessels, normal ducts and more. It is **not** healthy epithelium; the name comes from the shared cost table. |
| 255 | ignored | BCSS codes 0 (outside region) and 7 (exclude) | Never scored |

BCSS classes are remapped to WCSP order on load (`wcsp/labels.py`). Result files use the WCSP names, so `IoU_healthy` means BCSS "other".

### Splits

| Split | Contents | Use |
| --- | --- | --- |
| fit | Training-hospital tiles outside the dev regions | Cost tables, priors, U-Net training |
| dev | Every eighth training region, sorted by name | Choosing settings |
| val | Hospitals OL, LL, E2, EW, GM and S3, held out | Final scores only |

A region (ROI) is one annotated area of a slide; BCSS has 151. Tiles from one region never cross splits.

## 2. Quick start: three checks, no dataset needed

These need only the repository and its Git LFS files (about 690 MB: 185 cached probability tiles and one model checkpoint).

```sh
git lfs install
git clone https://github.com/urvib3/csci-401-capstone-histopathology.git
cd csci-401-capstone-histopathology
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/bcss_wcsp/requirements-training.txt
```

With `uv`, the equivalent is:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r experiments/bcss_wcsp/requirements-training.txt
```

The install pins `torch==2.5.1`, `torchvision==0.20.1` and `tiatoolbox==2.1.3`. It took about 10 minutes on a slow connection. On a Mac, the Python must be an Apple Silicon (arm64) build; see section 9 if `pip` reports a `torch` conflict.

**Check 1: recount the published validation scores (under one second).**

```sh
.venv/bin/python Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .
```

Expected: `"passed": true`, 3,229 scored tiles, 45 regions, and mIoU 0.670665 (U-Net) up to 0.678947 (connected-region moves). It reads saved per-tile confusion matrices only.

**Check 2: run the four validated methods on one real tile (about 4 minutes).**

```sh
.venv/bin/python Project_Docs_D7/BCSS/smoke_check.py
```

Expected: `"passed": true`, `"inputs_verified": 185`, `"dev_unet_miou": 0.6524144074620204`, and four methods whose `energy_after` is below `energy_before`. The script verifies the checkpoint and all 185 input checksums, recounts the U-Net baseline, then solves the top-left 256 px of tile 0 with pixel WCSP, multiscale WCSP, presence and region moves. Every solve must pass the same no-improving-move audit the experiments used. [Recorded output](smoke_report.json).

One cropped tile says nothing about accuracy. On this crop, three methods change pixel accuracy by less than 0.004 and region moves raise it from 0.549 to 0.579; the pooled results are in section 6.

**Check 3: run the tests (about 90 seconds).**

```sh
.venv/bin/python -m pytest tests -q
```

Expected: `121 passed`. The tests need no dataset.

## 3. Data, checkpoint and configuration

### Model checkpoint

`models/bcss_fullres_unet/best.pt` (147,627,952 bytes) is the trained full-resolution U-Net. Verify it and the shared inputs after cloning:

```sh
(cd models/bcss_fullres_unet && shasum -a 256 -c SHA256SUMS)
(cd data/fullres_multiscale_20261115 && shasum -a 256 -c --quiet SHA256SUMS && echo inputs OK)
```

The first command prints three `OK` lines. The second prints `inputs OK`, or names each file that failed. On Linux, `sha256sum -c` works in place of `shasum -a 256 -c`.

The pretrained TIAToolbox base weights (`fcn_resnet50_unet-bcss.pth`, 147 MB) download automatically from Hugging Face to `data/tiatoolbox/models/` the first time a classifier loads.

### Dataset: two routes

The experiments used two different tilings of the same 151 regions. Pick the one that matches the result you want to reproduce, and keep them in separate folders.

| | Route A: Kaggle release | Route B: upstream, preparation version 2 |
| --- | --- | --- |
| Used by | Central-256 experiments (Deliverables 5 to 7 recap table) | Full-resolution experiments (the checkpoint and section 6 headline results) |
| Tiles | 6,000 train / 2,768 val | 7,768 fit / 1,012 dev / 4,028 val at 0.25 microns per pixel |
| Size | 8.3 GB download, about 17 GB free while extracting | 151 regions fetched one by one; the one region prepared for this guide took 42 MB, so expect roughly 6 GB |
| Login | None | None |

```sh
# Route A (not re-run for this guide; the dataset was already on the test machine)
.venv/bin/python scripts/download_bcss.py --out data/bcss

# Route B (add --limit 1 to try a single region first)
.venv/bin/python scripts/prepare_bcss_upstream.py --workers 4 --out data_v2/bcss
```

Route B resumes per region and lists failures in `download_errors.json`. Start work only when `manifest.json` exists and says `"preparation_version": 2`. Its tiles are **not** byte-identical to Kaggle's, so scores from the two routes must not be compared. For Route B commands, set `WCSP_DATA` to the folder that contains it (`data_v2` above).

One Route B region was prepared for this guide. Its ground truth matched the shared dev input exactly, and the published checkpoint run on a CPU agreed with the cached GPU labels on 99.91% of that tile's pixels.

BCSS is released CC0. Cite Amgad et al., *Bioinformatics* 2019, doi:10.1093/bioinformatics/btz083. The images come from public TCGA slides and contain no patient identifiers. This is research code, not a diagnostic tool.

### Environment variables

There is no `.env` file, API key, database or secret anywhere in this pipeline. These shell variables only set locations and job sizes.

| Variable | Meaning | Default if unset |
| --- | --- | --- |
| `WCSP_DATA` | Folder that contains `bcss/` | **None. Set it.** |
| `WCSP_OUT` | Where probability caches and runs are written | **None. Set it.** |
| `BCSS_ROOT` | Dataset folder for the loader, training and inspection scripts | `data/bcss` |
| `TIATOOLBOX_HOME` | Where pretrained base weights are cached | `data/tiatoolbox` |
| `WCSP_FULLRES_CACHE`, `WCSP_FULLRES_OUT` | Cache and output roots for `bcss_multiscale_full512.yaml`; set by its runner | Set by `fullres_sweep.py` |
| `WCSP_ENV` | Virtual environment the SLURM scripts activate | `.venv`, or `/scratch1/$USER/envs/wcsp` in older scripts |
| `HF_HOME` | Hugging Face cache, set by SLURM scripts | `data/huggingface` |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | Set to 1 when many solver processes share a node | Library default |
| `DRY_RUN=1` | Makes the `submit_*.sh` helpers print jobs instead of submitting | Off |
| `EPOCHS`, `BATCH`, `DEV_LIMIT`, `PREDICT_SHARDS`, `TRAIN_JOB`, `BCSS_WEIGHTS`, `TRAIN_OUT_ROOT` | Overrides read by `slurm/submit_tonight.sh` and `slurm/train.sbatch` | 10, 4, 200, script values |
| `SLURM_ARRAY_TASK_ID` | Set by SLURM; selects the shard when `--shard` is omitted | Shard 0 |

### Experiment files

Each run is described by one YAML file in `experiments/bcss_wcsp/configs/`. Any value can be overridden on the command line with `--set section.key=value`.

| Key | Meaning |
| --- | --- |
| `dataset.root`, `dataset.split`, `dataset.full_tile` | Data folder; `fit`, `dev` or `val`; `true` scores all 512 px instead of the central 256 |
| `classifier.name` | `tia_unet` (pretrained), `tia_unet_native` (shift-and-stitch), `tia_unet_trained`, `tia_unet_fullres` (needs `checkpoint`) |
| `classifier.checkpoint`, `classifier.weights`, `classifier.cache_tag` | Trained weights; local copy of the base weights; cache folder name |
| `problem.lam`, `problem.alpha`, `problem.eta` | Pairwise strength; U-Net fidelity; distance exponent |
| `problem.table` | `handwritten`, `potts`, or a CSV such as `configs/tables/bcss_elicited.csv` (fitted from data) |
| `problem.types`, `problem.normalize`, `problem.temperature` | Neighbor types used; keep total pair weight fixed; soften probabilities |
| `solver.name` | `argmax`, `icm`, `toulbar2`, `blocks`, `chain`, `hierarchy`, `presence`, `clusters`, `min_region` (see `wcsp/solve/factory.py`) |
| `paths.cache`, `paths.runs` | Output locations, normally `$WCSP_OUT/cache` and `$WCSP_OUT/runs` |

## 4. Run the pipeline

All commands run from the repository root. Every command below was run for this guide on Route A data, on a laptop CPU.

```sh
export WCSP_DATA="$PWD/data" WCSP_OUT="$PWD/data/outputs"
CONFIG=experiments/bcss_wcsp/configs/bcss_presence.yaml

# 1. Cache U-Net probabilities for 4 dev tiles (about 2 s per tile after the weights download).
.venv/bin/python -m wcsp predict --config $CONFIG --split dev --limit 4

# 2. Build and solve the WCSP for those tiles (6 to 75 s per tile).
.venv/bin/python -m wcsp solve --config $CONFIG --split dev --limit 4 --run my_run

# 3. Merge results and print scores.
.venv/bin/python -m wcsp summarize --config $CONFIG --split dev --run my_run

# 4. Draw one tile. Take an id from the first column of per_sample.csv.
.venv/bin/python -m wcsp show --config $CONFIG --split dev --run my_run \
  --id TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0_0_0_size512
```

Remove `--limit 4` to use the whole split. `--limit N` picks N tiles spread evenly over the split, so the same N always gives the same tiles. The solve step prints one line per tile:

```text
1/4 TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0_0_0_size512: E 8937.6 -> 7439.4, changed 0.5%, 23.1s
```

`E` is the total cost before and after; it must not rise. `summarize` prints a row for `argmax` (the U-Net), a row for `wcsp`, and how often each breaks the biological rules. Step 4 writes this figure:

![Output of the show command: image, ground truth, U-Net, WCSP and changed pixels](assets/show_output.png)

### Use the trained full-resolution model

```sh
.venv/bin/python -m wcsp predict \
  --config experiments/bcss_wcsp/configs/tonight/full512.yaml --split dev --limit 2 \
  --set classifier.checkpoint=models/bcss_fullres_unet/best.pt
.venv/bin/python -m wcsp solve \
  --config experiments/bcss_wcsp/configs/tonight/full512.yaml --split dev --limit 2 --run full512_try
```

This took about 6 s per tile to predict and 2 to 4 minutes per tile to solve on a CPU, because the grid is four times larger. The config expects the base weights at `data/tiatoolbox/models/`; they are there after any pretrained run, or add `--set classifier.weights=null` to download them. The checkpoint was trained on Route B tiles, so use Route B data for meaningful scores.

To load the model from Python, see the [model notes](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/models/bcss_fullres_unet/README.md).

### Other commands

| Command | Purpose |
| --- | --- |
| `python -m wcsp compare --config C --split S --run B --against A` | Paired bootstrap of run B against run A on shared tiles |
| `python -m wcsp calibrate --config C --split dev` | Fit a temperature on cached dev probabilities |
| `python -m wcsp elicit --config C --split fit` | Build a class-pair cost table from fit ground truth |
| `python scripts/inspect_bcss.py --variant 512 --coarse --stitch` | Dataset statistics and a stitched region |
| `python benchmarks/bcss/scripts/train_experiments.py --architecture fullres --field full --root data_v2/bcss --out OUT` | Train the full-resolution U-Net (GPU; 10 epochs in the recorded run) |
| `python experiments/bcss_wcsp/make_figures.py --id TILE_ID` | Pipeline and example figures for one tile |

On a SLURM cluster, `experiments/bcss_wcsp/slurm/wcsp.sbatch` wraps any `python -m wcsp` command and takes one shard per array task: `sbatch --array=0-19 experiments/bcss_wcsp/slurm/wcsp.sbatch solve --config C --split dev --shards 20`. Edit the `#SBATCH --account` and `--partition` lines first; see section 10.

## 5. Methods and cost formulations

### Pixel WCSP

```text
E(x) = alpha * sum_p U_p(x_p)
     + lam * sum_(p,q) w_pq * b[x_p, x_q]

U_p(k) = -log(probability the U-Net gives class k at pixel p)
w_pq   = 1 / distance(p, q)^eta, normalized to sum to 1 over a pixel's neighbors
```

Each pixel has 24 neighbors, out to distance 2.8. The table `b` charges for unlike neighbors: the handwritten table from the project notes (for example dead next to healthy costs 10), or a table fitted from fit-split ground truth (`bcss_elicited.csv`). `lam = 0` returns the U-Net labels unchanged. The experiments settled on `lam = 8` with the fitted table.

![The 24-pixel neighborhood and the block scheme](assets/wcsp_costs_and_blocks.png)

**Solving.** Iterated conditional modes (ICM) changes one pixel at a time whenever that lowers the cost. The block scheme fixes a cross through the image, solves the four 100 px corners, then fixes the corners and solves the cross, and repeats. Toulbar2, an exact solver, is supported inside blocks, but at 2 to 20 seconds per block it found worse solutions than ICM on these 10,000 to 25,000 variable blocks. ICM is the default.

### Multiscale WCSP

Blocks of 4, 8 and 16 px become extra variables. Each block has its own unary cost (from the mean probability inside it) and neighbor costs. `mu` charges a child, per pixel of its area, for disagreeing with its parent block. `mu` is a consistency strength, not a decay rate.

![Multiscale block levels and their links](assets/multiscale.png)

### Class presence

Smoothing only acts at borders, so it cannot delete a wrong region. Presence first decides which classes a tile may contain. It scores all 31 non-empty class sets and keeps the cheapest:

```text
cost(S) = sum_p min_(k in S) U_p(k)  +  gamma * (-log P(S))
```

The first term is the U-Net evidence lost by dropping classes. `P(S)` is how often exactly that set occurs in fit-split ground truth. Classes outside the chosen set get a large unary penalty, then the usual WCSP runs. `gamma = 4000` was chosen on dev for full 512 px tiles.

![Presence: score class sets, drop the unlikely class, then smooth](assets/presence.png)

### Connected-region moves

After the WCSP reaches a point where no single change helps, this method proposes relabeling a whole connected region of the current labels at once. A proposal is accepted only if the exact total cost falls; pixels and blocks are then relaxed again. It makes at most two passes over the 32 largest regions of at least 64 px.

### What "converged" means

The final experiments remove all iteration caps and stop when an audit finds no single pixel or block whose relabeling lowers the cost. That is a **local** minimum. It is not a proof of the best possible labeling, and the region budget is finite.

## 6. Experiments and results

### How the work progressed

| Stage | What it established | Read more |
| --- | --- | --- |
| Pixel WCSP on the pretrained U-Net (central 256) | Smoothing gives a small, consistent gain: val 0.6489 to 0.6507 | [Deliverable 5](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/deliverables/deliverable_5.md), [package notes](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/wcsp/README.md) |
| Native and trained full-resolution U-Net, training-loss arms, distant pairs, solver comparison | A trained full-resolution model; ICM beats time-capped Toulbar2 | [Deliverable 6](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/deliverables/deliverable_6.md), [run plan](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/bcss_wcsp/TONIGHT.md) |
| Multiscale blocks and decay schedules | Small extra gain; 23 decay schedules added nothing | [Multiscale notes](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/bcss_wcsp/multiscale/FULLRES.md) |
| Rules fitted from data | Presence gives almost all of the rule gain; other rules add nothing on top | [Rules study](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/bcss_wcsp/rules/README.md) |
| 40 correction settings on the full-resolution model | Presence and region moves are the two best | [Experiment notes](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/bcss_wcsp/README.md) |
| Fixed-choice validation, November 29 | Both gains hold on 3,229 validation tiles | [Result bundle](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/experiments/bcss_wcsp/results/full512_20261129/README.md) |

### Full-resolution results

One frozen U-Net (the published checkpoint), Route B data, all 512 x 512 pixels scored, `lam = 8`. Dev is 185 tiles from 14 regions. Validation is 4,028 tiles from 45 regions; 3,229 are scored and 799 have no labeled pixels.

| Method | Dev mIoU | Validation mIoU | Validation gain over U-Net [95% interval] |
| --- | --- | --- | --- |
| U-Net | 0.652414 | 0.670665 | |
| Pixel WCSP | 0.654691 | 0.672414 | +0.001749 [0.001348, 0.002121] |
| Multiscale WCSP, `mu = 1` | 0.657038 | 0.673851 | +0.003186 [0.002411, 0.003917] |
| Presence, `gamma = 4000`, + multiscale | 0.664791 | 0.676341 | +0.005676 [0.003341, 0.007729] |
| **Connected-region moves** | **0.667026** | **0.678947** | **+0.008282 [0.003827, 0.012292]** |

Against their matched controls on validation: presence gains +0.002490 [0.000785, 0.004089] over multiscale WCSP, and region moves gain +0.006533 [0.002377, 0.010276] over pixel WCSP. Intervals resample the 45 regions 2,000 times with seed 0. Check 1 in section 2 recounts every validation number in this table.

![Gains over the U-Net on dev and validation](assets/results_full512.png)

**Read these results with three cautions.** The validation set had already been looked at in an earlier experiment, so this is an exploratory confirmation, not a fresh test. The dev intervals are not adjusted for having tried 40 settings. Gains are under one mIoU point; the larger errors come from the U-Net itself.

Mean solver time per validation tile on the cluster: pixel WCSP 109 s, multiscale 348 s, presence 328 s, region moves 157 s.

### Earlier central-256 results

Pretrained U-Net, Route A data, central 256 px scored, `lam = 8`. Dev is 185 tiles. These come from the [Deliverable 7 results page](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/deliverables/deliverable_7.md); their per-tile outputs are not in the repository, so they cannot be recounted here.

| Method | Dev mIoU | Validation mIoU |
| --- | --- | --- |
| U-Net | 0.7067 | 0.6489 |
| Pixel WCSP, handwritten table | 0.7097 | 0.6507 |
| Pixel WCSP, fitted table | 0.7090 | 0.6506 |
| Multiscale | 0.7107 | 0.6517 |
| Superpixel clusters | 0.7163 | 0.6544 |
| Presence | 0.7229 | 0.6550 |
| Presence + clusters | 0.7242 | 0.6564 |

Do not compare these with the full-resolution table: the model, the tiles and the scored field all differ.

### Before and after

![Presence on three dev tiles: U-Net, corrected labels and changed pixels](assets/examples_presence.png)

Presence removes a class the U-Net invented. In the first two tiles the false "other" (pink) becomes stroma; in the third, false necrosis is removed.

![Region moves: a median improvement and a median failure](assets/examples_region_moves.png)

Region moves relabel whole regions. In the last column, green marks fixed pixels, red marks pixels that were right and are now wrong, and orange marks pixels still wrong. Across validation, region moves fixed 9.2 million pixels and broke 6.3 million. Both examples were picked after looking at dev results, so they illustrate behavior and are not evidence.

### Why some methods help more

The U-Net's larger errors are whole regions with the wrong class, or a class that should not be in the tile. Pair costs act only along borders, so they tidy edges and leave such regions alone. Presence and region moves change whole regions, which is where the gains come from. An earlier upper-bound test (Deliverable 6, central 256) found that 23% of WCSP errors were a class the tile does not contain, and that removing exactly those would reach 0.7532 dev mIoU. Presence reached 0.7229 on that set, so choosing the class set is still the bottleneck.

## 7. Reproducing the published experiments

**What is in the repository:** code, configs, cost tables, the fitted priors, the checkpoint, the 185 dev probability tiles, both frozen protocols, and compact results with per-tile validation confusion matrices.

**What is not:** the datasets, the validation probability cache (3,229 tiles, 9.4 GB), and per-tile solver outputs. Those exist only on the original cluster account, where they were archived on 6 December 2026. See section 10.

| Goal | Route |
| --- | --- |
| Check the published numbers | Section 2, check 1 |
| Run the four final methods on dev tiles | `smoke_check.py` shows the exact calls; loop over tiles and drop the crop. Budget 2 to 6 minutes per tile per method |
| Exact replay of the dev study | Needs Route B data for image-based settings; presence and connected-region settings need only the shared inputs |
| Exact replay of validation | Needs the original validation cache (section 10). Unpack it at the repository root, then run `python3 Project_Docs_D7/Architecture/verify_validation_cache.py`, which checks every tile against `validation_protocol.json` |
| Approximate replay of validation | Rebuild Route B data, run `fullres_validation.py freeze`, `predict` and `prepare` with the checkpoint into a **new** output folder. Probabilities differ slightly by hardware (a CPU rerun agreed with the cached GPU labels on 99.9% of one tile's pixels), so hashes will not match and scores can shift in late decimals |

The published runs pinned the SHA256 of every source file. Of the 59 pinned files, five have since changed on `main`, and this guide's test fix changed four more. The runners refuse to resume an old output folder when a hash differs. That is intended. To resume old outputs, rebuild the exact sources into an isolated folder:

```sh
.venv/bin/python experiments/bcss_wcsp/multiscale/frozen_runtime.py
```

It restores the recorded files from commit `476d1b9` under `data/runtime/bcss_20261122/` and leaves your checkout alone. It needs the original `data/fullres_corrections_20261122/protocol.json`. For any new experiment, use a new output folder with the current code.

## 8. File and output reference

| Path | Contents |
| --- | --- |
| `wcsp/` | The package: labels, problem, solvers, classifiers, evaluation, command line |
| `benchmarks/bcss/loader/` | Dataset reader, class tables, metrics |
| `benchmarks/bcss/scripts/` | U-Net training and baseline evaluation |
| `scripts/` | Dataset download, upstream preparation, inspection |
| `experiments/bcss_wcsp/configs/` | Experiment YAML files; `tables/` holds cost tables and priors; `sweeps/` holds dev sweeps |
| `experiments/bcss_wcsp/multiscale/` | Full-resolution runners and the audited solver used for final results |
| `experiments/bcss_wcsp/rules/` | Rule statistics and the presence prior fit |
| `experiments/bcss_wcsp/slurm/` | Cluster job scripts and submission helpers |
| `experiments/bcss_wcsp/results/full512_20261129/` | Final results: `validation.json`, `corrections_dev.json`, both protocols, `validation_confusions.npz`, `scores.csv` |
| `experiments/bcss_wcsp/results/full512_20261123/` | Earlier snapshot: presence prior, appearance model, provenance |
| `models/bcss_fullres_unet/` | Checkpoint (Git LFS), training settings and log |
| `data/fullres_multiscale_20261115/` | 185 dev inputs (Git LFS) and their protocol |
| `tests/` | 121 tests; no dataset needed |

Everything else under `data/` is ignored by Git.

**Probability cache**, `$WCSP_OUT/cache/bcss/<classifier>/<split>/shard_0000_of_0001.npz`: `ids`, and `probs` as float16 with shape (tiles, 5, H, W) in WCSP class order.

**Shared dev input**, `data/fullres_multiscale_20261115/inputs/NNNN.npz`: `probs` float16 (5, 512, 512), `target` uint8 (512, 512) with 255 ignored, and `id`.

**Run folder**, `$WCSP_OUT/runs/<run>/<split>/`:

| File | Contents |
| --- | --- |
| `config.json` | Every effective setting of the run |
| `shard_*.npz` | `ids`, `argmax` and `wcsp` label maps, per-tile confusion matrices (rows truth, columns prediction) and rule counts |
| `shard_*.csv` | One row per tile: energies before and after, changed fraction, seconds, and iteration counts with `stop_reason` |
| `shard_*.iterations.jsonl` | One JSON line per solver event (each ICM sweep, each Toulbar2 search) and a `sample_end` line per tile |
| `trace_*.jsonl` | Energy after each solver step, for solvers that record steps |
| `summary.csv`, `per_sample.csv`, `bootstrap.json` | Written by `summarize`: pooled scores, merged rows, WCSP against U-Net interval |
| `<tile id>.png` | Written by `show` |

A step that finds its output file already present skips it. Delete the run folder, or use a new `--run` name, to redo a run.

## 9. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Cannot install torch and torch==2.5.1` | The Python is an Intel (x86_64) macOS build, for which this `torch` has no package. Check with `python -c "import platform; print(platform.machine())"`. Use an arm64 Python, for example `uv venv --python 3.12 .venv`, or Linux |
| `smoke_check.py` says a file is a Git LFS pointer | Run `git lfs install` then `git lfs pull` |
| `sha256sum: command not found` | macOS: use `shasum -a 256 -c SHA256SUMS` |
| A folder literally named `$WCSP_OUT` appears | `WCSP_OUT` or `WCSP_DATA` was not exported. Export both, delete the stray folder |
| `.../BCSS_512/train_512 not found` | `WCSP_DATA` must be the folder that **contains** `bcss/`. If the path starts with a literal `$WCSP_DATA`, the variable is not exported. Otherwise run a download route from section 3 |
| `solve` prints no tile lines, then `summarize` fails with `ValueError: Input must be 1- or 2-d` | No cached probabilities for those tiles, so the run is empty. Delete the run folder, then run `predict` with the same `--config`, `--split` and `--limit` |
| `... exists; skipping.` | That shard was already written. Use a new `--run` name or delete the folder |
| Scores did not change after swapping checkpoints | Cached probabilities are reused without checking the checkpoint. Use a fresh `WCSP_OUT` or a new `classifier.cache_tag` |
| `FileNotFoundError` for `data/outputs/tonight/full512/best.pt` | Older configs point at the original path. Add `--set classifier.checkpoint=models/bcss_fullres_unet/best.pt` |
| `Frozen source/input changed ... use a new output root` | You are resuming a published run with newer code. See section 7 |
| `the cross is ... px wide` | The block scheme needs a grid of at least 203 px per side. Use `solver.name=icm` for small grids |
| `a H x W grid does not split into 16 px blocks` | Multiscale needs sides divisible by 16 |
| Toulbar2 is slow or returns no change | Expected on large blocks. Use ICM, or set `time_limit`; `time_limit: null` removes the limit |
| Lower energy but lower mIoU | Normal. The solver minimizes cost, and cost is only a model of correctness. Compare on dev before trusting a setting |
| `FutureWarning: torch.load ... weights_only=False` | Harmless with these pinned versions. Load only checkpoints you trust |

## 10. Cluster, storage and expiry

The large runs used USC's Discovery cluster through SLURM. Nothing in the pipeline depends on that cluster, but the job scripts name its accounts and paths.

| Item | Where it appears | What a new owner must do |
| --- | --- | --- |
| SLURM accounts `dilkina_1463`, `biyik_1165`, `jessetho_1732`; partitions `main`, `gpu`, `nlp_hiprio` | `#SBATCH` lines in `experiments/bcss_wcsp/slurm/` | Replace with your own account and partition. These allocations belong to USC faculty; student access ends with enrollment or project membership. **No end date is recorded in the repository: confirm it with the stakeholder.** |
| Paths under `/scratch1/$USER` and `/scratch2/rnene` | Older SLURM scripts, `settings.json`, protocol files | Informational in result files. Override `WCSP_ENV`, `WCSP_DATA` and `WCSP_OUT` when submitting |
| Validation cache and per-tile outputs | Three tar archives in `/scratch2/rnene/handoff_20261206/` on Discovery, readable only by the original account | **Open handoff item:** copy the archives to stakeholder-owned storage before that account closes. Scratch storage is not a backup. Sizes, checksums and restore steps are below |
| Git LFS files (about 690 MB) | `models/`, `data/fullres_multiscale_20261115/inputs/` | Stored against the GitHub repository owner's LFS quota. If clones fail with a quota message, the owner must raise the quota or mirror the files |
| Dataset and base-weight downloads | Kaggle, the public HistomicsTK server, Hugging Face | Public and unauthenticated today. They are third-party services; keep your own copy of the prepared data |

### Validation cache archives

Made on 6 December 2026 by [`create_handoff_20261206.sh`](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/create_handoff_20261206.sh), which first checked the published protocol hash and the count of 3,229 tiles. Each archive unpacks to its original folder under `data/`.

| Archive | Size | Contents |
| --- | --- | --- |
| `fullres_multiscale_val_20261115.tar` | 9.39 GB | Validation probability cache: the inputs every validation run reads |
| `fullres_followup_val_20261129.tar` | 1.74 GB | Per-tile outputs of the four validation methods |
| `fullres_corrections_20261122.tar` | 1.23 GB | Dev study outputs, the frozen protocol and the fitted priors |

Archive checksums are in [`deliverables/handoff_20261206/SHA256SUMS`](https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/deliverables/handoff_20261206/SHA256SUMS). To restore, from the repository root:

```sh
(cd /path/to/archives && sha256sum -c SHA256SUMS)
for name in fullres_multiscale_val_20261115 fullres_followup_val_20261129 fullres_corrections_20261122; do
  tar -xf /path/to/archives/$name.tar
done
python3 Project_Docs_D7/Architecture/verify_validation_cache.py
```

The last command is the [runbook](../Architecture/RUNBOOK.md)'s read-only check; it prints `"passed": true` only when every tile matches the published protocol. The restore steps were written from the archive layout and have **not** been run on a second machine.

There is nothing to rotate: the pipeline has no keys or tokens. Backups that matter are the Git repository itself (code, results, LFS files) and a copy of the prepared dataset.

## 11. Extending the pipeline

1. **Start from the shared dev inputs.** They let you try a new correction with no dataset and no GPU. `smoke_check.py` is a 100-line template: load a tile, build the problem, call a solver, score it.
2. **Add a solver.** Implement `solve(problem, init)` returning a `SolveResult` (`wcsp/solve/base.py`) and register a name in `wcsp/solve/factory.py`. Never return a higher energy than you were given. Fill `stats` with a `solver` name and `stop_reason` so the run CSV records your iteration counts.
3. **Add a classifier.** Return a `Prediction` with (5, H, W) probabilities in WCSP order and add a branch in `pipeline.classifier_for`. Give it its own `cache_tag`.
4. **Add a cost table or prior.** Fit it on the **fit** split only (`python -m wcsp elicit`, `rules/fit_presence_prior.py`) and commit the file under `configs/tables/`.
5. **Keep the protocol.** Fit on fit, choose on dev, write the chosen settings down, then score validation once. Always compare with a matched control that differs in one thing, and report the paired interval from `compare`.
6. **Use a new output folder** for every changed setting, checkpoint or code version. Do not write into a published run folder.
7. **Add a test** in `tests/` for new behavior: zero strength must reproduce the baseline, and energy must not rise.

### Limits and next steps

- The validation cohort was inspected before the final runs. An untouched test set would need new annotated regions or a new split made before any tuning.
- Gains are small next to the U-Net's own errors. The dev upper-bound tests point at class identification and at training the U-Net to keep regions whole.
- Presence strength `gamma` scales with tile area; it was tuned for 512 px tiles and must be retuned for other sizes.
- Region moves break many correct pixels while fixing more. A better acceptance rule is the obvious next experiment.
- `healthy` in file names means BCSS "other". Renaming it would touch every result file, so it was left.
- Full-resolution solving is slow on a CPU: 2 to 6 minutes per tile per method. The validation study used up to 512 cluster CPUs.
- `HierarchySolver` in `wcsp/solve/` reports no iteration counts; the audited version in `experiments/bcss_wcsp/multiscale/convergence_solver.py` does.
- The validation cache is archived with checksums but still sits on one account's scratch storage (section 10).

## 12. Verification, handoff and sources

**Run for this guide on 5 December 2026** (macOS arm64, Python 3.12.13, fresh worktree of `main` at `c285a66`): Git LFS download and both checksum files; `uv` install of the pinned requirements; `python -m wcsp --help`; all 121 tests; `verify_bcss_saved.py`; `smoke_check.py`; `predict`, `solve`, `summarize` and `show` on four Route A dev tiles with the pretrained model; `predict`, `solve` and `summarize` on two tiles with the published checkpoint; the automatic base-weight download; Route B preparation of one region, with inference on its 35 tiles; and reachability of the Kaggle, BCSS metadata and Hugging Face download addresses. Details are in [verification.json](verification.json).

**Not run:** the 8.3 GB Kaggle download and Route B for the other 150 regions; U-Net training; any GPU or SLURM job; any full dev or validation experiment; the frozen-source recovery helper, which needs cluster files. No experiment was rerun and no published result changed.

**Code change made with this guide:** four tests in `tests/wcsp/test_iteration_instrumentation.py` failed on `main` because the solver changes they test had never been committed. The solvers now record iteration counts and stop reasons, and `solve` writes `shard_*.iterations.jsonl`. This is bookkeeping only: the same tile solved with the old and new code gave identical labels and energies for pixel, multiscale, presence and Toulbar2 chain solvers. See [HANDOFF.md](HANDOFF.md).

Sources:

- Final results and protocols: `experiments/bcss_wcsp/results/full512_20261129/`; snapshot and priors: `results/full512_20261123/`.
- Method code: `wcsp/solve/`, `experiments/bcss_wcsp/multiscale/correction_methods.py` and `convergence_solver.py`.
- Experiment notes: `experiments/bcss_wcsp/README.md`, `TONIGHT.md`, `multiscale/FULLRES.md`, `multiscale/FULLRES_VALIDATION.md`, `rules/README.md`.
- Model: `models/bcss_fullres_unet/README.md`. Shared inputs: `data/fullres_multiscale_20261115/README.md`.
- [BCSS dataset](https://github.com/PathologyDataScience/BCSS), CC0; [Kaggle release](https://www.kaggle.com/datasets/whats2000/breast-cancer-semantic-segmentation-bcss).
- [TIAToolbox](https://github.com/TissueImageAnalytics/tiatoolbox) 2.1.3 and its `fcn_resnet50_unet-bcss` weights.
