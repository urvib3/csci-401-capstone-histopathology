# Architecture and Maintenance Reference

**Scope:** how the histo-wcsp repository fits together: components, data flow, design choices, command reference and where every data file and artifact lives. This is a companion to the [PanNuke guide](../PanNuke/README.md) and the [BCSS guide](../BCSS/README.md). Those guides explain how to run each study. This reference explains the system around them. Day-to-day operation (logs, failures, backup/restore, recovery, access) is in the [operations runbook](RUNBOOK.md).

**Owner:** Abhishek Kakolla · **Original review:** `c285a66` (5 December 2026); integration corrections checked against `3c8f7af` on 6 December 2026 · [PDF](Architecture_Reference.pdf) · [HTML](index.html) · [Runbook](RUNBOOK.md)

## 1. What the system is

The project labels tissue in histopathology images. A neural network first predicts class probabilities, and a **Weighted Constraint Satisfaction Problem (WCSP)** then refines the labels using biological rules. Each labeling gets a cost: a *unary* term trusts the network (−log p) and a *pairwise* or higher-order term penalizes label arrangements that are biologically unlikely. A solver searches for a low-cost labeling, and the result is scored against pathologist ground truth.

There are two study pipelines that share this idea:

| Pipeline | Dataset | Network (frozen or fine-tuned) | WCSP variables | Main code |
| --- | --- | --- | --- | --- |
| **BCSS** | Breast Cancer Semantic Segmentation, 512 px tiles, 5 tissue classes | TIAToolbox ResNet-50 U-Net, plus a trained full-resolution head | One per pixel, with optional 4/8/16 px coarse blocks | `wcsp/` package, `experiments/bcss_wcsp/` |
| **PanNuke** | PanNuke folds, 256 px patches, 5 nucleus types + background | Frozen TIAToolbox HoVer-Net (`hovernet_fast-pannuke`) | One per pixel (earlier work) or one per detected nucleus (organ type-set model) | `experiments/pannuke_wcsp/` (self-contained scripts) |

**It is research code, not a service.** There is no server, database, user accounts, application API keys or live inference endpoint. Everything runs as command-line jobs on a laptop or on USC CARC (SLURM). It reads public datasets and writes files. The only hosted pieces are the GitHub repository, Git LFS storage and the static GitHub Pages site. Requirements about databases, secrets rotation or service uptime are therefore **N/A**; see [runbook section 8](RUNBOOK.md#8-access-expiry-and-credential-rotation).

![System overview: data, models, caches, WCSP solve, results and publication](assets/system_overview.svg)

## 2. Repository map

| Path | What lives there | Tracked in Git? |
| --- | --- | --- |
| `wcsp/` | The pixel-level WCSP package (BCSS pipeline): labels, problem building, solvers, classifiers, evaluation, CLI. See [section 4](#4-the-wcsp-package). | Yes |
| `benchmarks/bcss/loader/` | BCSS dataset loader: `BCSSDataset`, class lookup tables, `CellGrid`, statistics, metrics, optional PyTorch adapter. | Yes |
| `benchmarks/bcss/scripts/` | BCSS baselines and training: `evaluate_pretrained.py`, `train_unet.py`, `train_fullres_unet.py`, `train_experiments.py`, clustering and DINO feature baselines. | Yes |
| `benchmarks/pannuke/` | PanNuke inspection scripts, HoVer-Net inference notebook, a two-array sample (`data/sample_fold2/`). | Yes (sample only) |
| `experiments/bcss_wcsp/` | BCSS experiment layer: YAML configs, cost tables, sweep lists, SLURM scripts, multiscale/full-resolution runners, analysis scripts, figures and `results/` archives. | Yes |
| `experiments/pannuke_wcsp/` | PanNuke experiments, one dated folder per study (`pannuke_d4`, `pannuke_d5`, `hierarchy_20261109`, `instances_20261114`, `presence_20261114`, `organ_wcsp`, ...). Each folder has its own README, scripts and saved results. | Yes (except `cache/` folders) |
| `models/bcss_fullres_unet/` | Selected BCSS full-resolution U-Net checkpoint `best.pt`, training log/settings, `SHA256SUMS`. | `best.pt` via **Git LFS** |
| `data/fullres_multiscale_20261115/` | 185 frozen BCSS development inputs (probabilities + ground truth) and `protocol.json`. The only tracked part of `data/`. | `inputs/*.npz` via **Git LFS** |
| `data/` (everything else) | Local datasets, caches, outputs, runtime copies, logs. Ignored by `/data/` in `.gitignore`. | **No** |
| `scripts/` | `download_bcss.py` (Kaggle release), `prepare_bcss_upstream.py` (0.25 MPP ROIs from HistomicsTK), `inspect_bcss.py`. | Yes |
| `tests/` | `pytest` suite: `tests/wcsp/` (solver, model, pipeline, presence, hierarchy, instrumentation) and BCSS loader/method tests. Runs without datasets. | Yes |
| `sample_problems/` | Warm-up WCSPs (n-queens, sudoku, TSP, MST, crosswords) solved with toulbar2. Not used by the pipelines. | Yes |
| `deliverables/` | Course deliverable write-ups (D3 to D7) and the `figures_20261123/` scripts and images. | Yes |
| `docs/` | GitHub Pages source. `docs/index.html` redirects to `docs/deliverable7/` (the D7 results page). `docs/design/` holds design notes. | Yes |
| `Project_Docs_D7/` | D7 handoff: `PanNuke/` guide, `Architecture/` (this reference and runbook), `QA_Handoff/` evidence pack, `tasks.md`. | Yes |

## 3. Data flow

### BCSS

![BCSS data flow through the wcsp package](assets/bcss_dataflow.svg)

1. **Config.** A YAML file in `experiments/bcss_wcsp/configs/` names the dataset, classifier, problem settings, solver and output paths. `--set section.key=value` overrides any value from the command line, e.g. `--set problem.lam=4`.
2. **Data.** `wcsp/data/bcss.py` wraps `benchmarks.bcss.loader.BCSSDataset` (variant `512`). It defines three splits: **fit** (train ROIs not in dev; used for statistics and calibration), **dev** (every 8th train ROI by sorted name; used for tuning) and **val** (held-out hospitals OL, LL, E2, EW, GM, S3; used only for final numbers). Labels are remapped from BCSS order (tumor, stroma, inflammatory, necrosis, other) to WCSP order (neoplastic, inflammatory, connective, dead, healthy). The pretrained U-Net only predicts the central 256 × 256, so the default grid is that window. `full_tile=True` scores the whole 512 × 512 tile.
3. **predict.** `pipeline.predict` runs the classifier once and writes float16 probabilities to `ProbStore`: `$WCSP_OUT/cache/<dataset>/<classifier or cache_tag>/<split>/shard_<i>_of_<n>.npz`.
4. **build.** `wcsp.model.problem.build_problem` turns probabilities into a `GridProblem`: unary costs `alpha · −log p` (with temperature), forward neighbor offsets and weights `lam / d^eta`, the symmetric `b` table, and optional contrast/instance `change` terms and sampled long-range edges.
5. **solve.** `wcsp.solve.factory.get_solver(spec)` builds the solver tree from the config's `solver:` dictionary. Every solve starts from the argmax labeling and returns a `SolveResult` (labels, energy, seconds, optional lower bound, trace, info and stats).
6. **score and save.** The pipeline scores argmax and WCSP labels against ground truth (pixel confusion matrices, rule-violation pair counts). It writes `shard_*.npz`, `shard_*.csv` and `shard_*.iterations.jsonl` into `$WCSP_OUT/runs/<run>/<split>/`, next to a copy of the resolved `config.json`.
7. **summarize / compare.** These read only the run directory. They write `summary.csv`, `per_sample.csv`, `bootstrap.json` (paired ROI bootstrap) and `compare_vs_<run>.json`.

The November full-resolution studies (`experiments/bcss_wcsp/multiscale/`) follow the same model but have their own runners (`fullres_sweep.py`, `fullres_validation.py`, `fullres_followup_validation.py`, `correction_methods.py`). They read probability caches produced by the full-resolution U-Net, and the source files they run are pinned by SHA256 in a protocol file. See [section 5](#5-design-choices-and-why) and runbook section 7.3.

### PanNuke

![PanNuke organ pipeline](assets/pannuke_dataflow.svg)

The PanNuke studies are self-contained Python scripts under `experiments/pannuke_wcsp/`. They do **not** use the `wcsp` package; `wcsp/data/pannuke.py` and `wcsp/evaluate/nuclei.py` are an untested early start and are not on the PanNuke results path. The reference pipeline is the organ study:

- `organ_wcsp/run_all.py --organ <Tissue> {prepare,infer,dev,test}` is the general organ driver used for Adrenal. The preserved Colon experiment instead uses `organ_wcsp/colon/run_all.py` on branch `organ-wcsp-colon` at `1ac322c`; use that archive's README and frozen protocol when reproducing Colon. `organ_wcsp/breast/run_all.py {prepare,infer_dev,dev,infer_test,test,...}` is the Breast pilot with its own frozen protocol.
- **prepare** writes `split.json` (fit/dev/test patch IDs, seed, excluded IDs). **infer** runs HoVer-Net on the needed patches and caches `pred_<id>.npz`, `gt_<id>.npz` and `rgb_<id>.npy` in `organ_wcsp/cache/` (342 MB locally, not tracked). **dev** fits priors on fit patches, tunes each family on dev and writes `frozen.json`. **test** scores the frozen settings once and writes `evaluation.json`, `per_patch.csv` and `confusions.npz`.
- The inference and nucleus code is imported from sibling folders (`instances_20261114/prepare.py`, `presence_20261114/`) by path, so folder depth matters. The PanNuke guide's replay recipe uses a same-depth sibling folder for this reason.

Full commands, expected outputs and the checkpoint hash are in the [PanNuke guide](../PanNuke/README.md).

## 4. The wcsp package

Import graph (top to bottom; arrows mean "uses"):

```text
cli.py -> pipeline.py -> data/        (BCSS adapter -> benchmarks.bcss.loader)
                       -> classifiers/ (TiaUNet, FullResTiaUNet -> torch, tiatoolbox; ProbStore)
                       -> model/       (build_problem -> neighborhood, tables, unary, pairwise)
                       -> solve/       (factory -> argmax, icm, blocks, toulbar2, chain,
                                        presence, hierarchy, clusters, regions; energy, condition)
                       -> evaluate/    (pixel, rules, compare, elicit, nuclei)
config.py, labels.py: imported everywhere
```

| Module | Key objects | Notes |
| --- | --- | --- |
| `config.py` | `ProblemConfig` (frozen dataclass of energy knobs), `ExperimentConfig`, `load_config`, `apply_overrides` | Unknown problem keys raise an error, so a typo in a sweep fails loudly. Paths expand environment variables. |
| `labels.py` | Label order, `BCSS_TO_WCSP`, `IGNORE` (255), colours | WCSP order everywhere: neoplastic, inflammatory, connective, dead, healthy. |
| `data/` | `Sample` (id, image, target, meta), `SampleList`, `load_dataset`, `select`, `parse_shard` | `select` spreads `--limit N` evenly over a split before sharding, so a limited run is still representative. |
| `classifiers/` | `Prediction` (probs, optional instances/informative mask), `TiaUNet` (`native` shift-and-stitch option), `TrainedTiaUNet`, `FullResTiaUNet`, `ProbStore`, `fit_temperature` | Heavy imports (torch, tiatoolbox) are loaded lazily, so solving from cached probabilities needs only NumPy and friends. |
| `model/` | `GridProblem`, `build_problem`, `load_table` (`handwritten`, `potts` or CSV), `distance_weights`, `forward_offsets`, `sample_long_edges` | Neighbor "types" 1 to 5 are distance shells up to 2√2 px. `normalize: true` keeps total pairwise weight fixed when `eta` or `types` change. |
| `solve/` | `Solver` protocol, `SolveResult`, `get_solver`, `energy`, `condition` | See the solver table below. `condition` fixes pixels and folds their costs into neighbors, which is how block solvers work on sub-problems. |
| `evaluate/` | `pixel_confusion`/`pixel_report`, `pair_counts`/`rule_report`, `paired_bootstrap`/`contrast_bootstrap`, `pmi_table` | Bootstraps resample ROIs (tissue regions), not tiles, because tiles from one ROI are correlated. |
| `pipeline.py`, `cli.py` | `predict`, `calibrate`, `solve`, `summarize`, `compare` | Each shard writes its own files, and an existing shard file is skipped. That makes re-submitting a SLURM array safe. |

Solvers, as written in a config's `solver:` block:

| `name` | What it does | Typical spec |
| --- | --- | --- |
| `argmax` | Network's top label per pixel (baseline; also every solver's starting point) | `{name: argmax}` |
| `icm` | Iterated conditional modes: greedy single-pixel moves until no move lowers energy or `max_sweeps` is reached | `{name: icm, max_sweeps: 50}` |
| `toulbar2` | Exact/anytime branch-and-bound via `pytoulbar2` on a (sub)problem, with a time limit | `{name: toulbar2, time_limit: 20}` |
| `blocks` | Block coordinate descent: the notes' 100/56/100 cross layout (or `tile`/`whole`), running `inner` on each block | `{name: blocks, block: 100, max_rounds: 4, inner: {name: icm}}` |
| `chain` | Runs stages in order, each starting from the previous labels (e.g. ICM then toulbar2) | `{name: chain, stages: [...]}` |
| `hierarchy` | Pixel solve plus coarse 4/8/16 px block variables tied to children by `mu` | `{name: hierarchy, levels: 3, mu: 1, pixel: {...}}` |
| `presence` | Chooses an allowed tissue-class set per tile from a fitted prior (weight `gamma`), then solves inside it | `{name: presence, gamma: 4000, prior: <json>, inner: {...}}` |
| `clusters` | Superpixel/cluster-level labels, optionally refined at pixel level | `{name: clusters, n_segments: 256, refine: {...}}` |
| `min_region` | Removes regions smaller than a per-class minimum area | `{name: min_region, min_area: {3: 1024}, inner: {...}}` |

The connected-region move method in the November 29 BCSS results lives in `wcsp/solve/regions.py` and `experiments/bcss_wcsp/multiscale/correction_methods.py`.

## 5. Design choices and why

| Choice | Reason | Consequence for maintainers |
| --- | --- | --- |
| **Cache classifier probabilities once, solve many times** | The network costs far more than one WCSP solve, and sweeps run hundreds of solver settings on the same tiles. | `predict` and `solve` are separate commands. Deleting a cache forces re-inference; changing a classifier needs a new `cache_tag` or classifier name so caches don't mix. |
| **One `.npz` per shard, not per sample** | CARC scratch file-count limits; one file per shard keeps inode use low. | Never hand-edit shard files. Re-run the shard instead (see runbook). |
| **Probability-cache writes use a temporary name, then `replace`** | `ProbStore.write` prevents an interrupted cache write from masquerading as a complete cache shard. | This guarantee is specific to probability caches. `pipeline.solve` writes result CSV/NPZ files directly and skips an existing NPZ; validate suspect result files and preserve/move an interrupted run before recomputing (runbook section 7.2). |
| **Existing outputs are skipped, never overwritten** | Makes SLURM arrays resumable and protects finished results. | To recompute, delete the specific shard files or use a new `--run` name. |
| **Every solve starts from argmax and energy can only go down** | ICM and block descent are monotone, so WCSP is never worse than the network by its own cost. Accuracy is the open question, and it is measured against ground truth. | A WCSP energy higher than the argmax energy means a bug. |
| **ICM inside blocks as the default inner solver** | With 20 s per block, toulbar2 found much worse solutions than ICM on 10k to 25k-variable blocks (`experiments/bcss_wcsp/analysis/toulbar2_benchmark_*.json`). | toulbar2 stays available for small blocks and hybrid chains. |
| **Split by ROI and hospital; tune on dev, report val once** | Tiles from the same ROI are correlated. BCSS val holds out whole hospitals, and the PanNuke organ studies freeze settings before test. | Do not choose settings from val/test results. Later sweeps that reused an inspected cohort are labelled exploratory in the guides. |
| **ROI-level paired bootstrap for intervals** | Gains are small (about 0.002 to 0.008 mIoU). Pairing on the same tiles and resampling ROIs gives honest intervals. | Report intervals with every gain; `compare` does this for run pairs. |
| **Frozen protocols with SHA256 of sources, data and configs** | Long validation runs must use exactly the code that was frozen. Editing a source file mid-run once interrupted jobs (BC-03). | Runners check hashes and refuse to start on a mismatch. `frozen_runtime.py` rebuilds the exact sources into `data/runtime/` instead of changing the checkout. |
| **PanNuke studies as dated, self-contained folders** | Each study kept its own protocol and receipts and never changed an earlier one. | Fixes go into a new folder; archived folders are evidence. Shared code is imported by path. |
| **Large binaries in Git LFS, datasets never in Git** | Repository size, and datasets have their own licences and hosts. | A clone without LFS has pointer files; see runbook section 6.2. |
| **Lazy imports for torch/tiatoolbox** | Solving and tests run on machines without a GPU stack. | Tests additionally need `pandas`, `pyyaml` and `scipy`; see the runbook setup or use the pinned BCSS environment. Inference needs the pipeline-specific dependencies. |

## 6. Command and script reference

### `python -m wcsp` (BCSS)

Run from the repository root. Every command takes `--config <yaml>` and optional `--set key=value` overrides.

| Command | Key options | Reads | Writes |
| --- | --- | --- | --- |
| `predict` | `--split`, `--shard i/n` or `--shards n` with `$SLURM_ARRAY_TASK_ID`, `--limit`, `--batch-size` | dataset, classifier weights | `$WCSP_OUT/cache/.../shard_i_of_n.npz` |
| `calibrate` | `--split dev` | cache | `temperature.json` in the cache dir (used when `classifier.temperature: auto`) |
| `solve` | `--split`, `--shard`/`--shards`, `--run NAME`, `--limit` | cache, dataset ground truth | `$WCSP_OUT/runs/NAME/<split>/shard_*.{npz,csv}`, `config.json`, `trace_*.jsonl` |
| `summarize` | `--run NAME` | run dir | `summary.csv`, `per_sample.csv`, `bootstrap.json` |
| `compare` | `--run B --against A` | both run dirs | `compare_vs_A.json` in run B |
| `elicit` | `--split fit`, `--out` | dataset ground truth | data-derived cost table CSV + JSON stats |
| `show` | `--run NAME --id SAMPLE`, `--out` | run dir, dataset | comparison PNG |

### SLURM wrappers (`experiments/bcss_wcsp/slurm/`)

| Script | Purpose |
| --- | --- |
| `wcsp.sbatch` | Any `python -m wcsp` command as a CPU array job; each task takes one shard. |
| `sweep.sbatch` | One `solve` + `summarize` per line of a sweep file (`configs/sweeps/*.txt`). |
| `train.sbatch`, `train_loss_arms.sbatch`, `train_fm.sbatch` | GPU training of U-Net variants. |
| `prepare_bcss_v2.sbatch` | Runs `scripts/prepare_bcss_upstream.py` (preparation version 2 at 0.25 MPP). |
| `fullres_*.sbatch`, `corrections_*.sbatch`, `followup_*.sbatch` | Full-resolution multiscale, correction-method and follow-up validation stages. Submit them through the matching `submit_*.sh`, which chains dependencies. |
| `publish_followup.sh` | Commits the finished follow-up export. It refuses until all 40 dev settings and 4 validation arms are complete. Needs GitHub + Git LFS authentication. |

### Other entry points

| Script | Purpose |
| --- | --- |
| `scripts/download_bcss.py [--out data/bcss]` | Download and extract the Kaggle BCSS release (about 8.3 GB zip, about 17 GB free space while extracting). Resumes partial downloads. |
| `scripts/prepare_bcss_upstream.py` | Rebuild BCSS at 0.25 MPP from the official ROI metadata via the public HistomicsTK API. Writes `data/bcss/manifest.json`. |
| `benchmarks/bcss/scripts/train_fullres_unet.py`, `train_experiments.py` | Train the full-resolution head / controlled training arms. Select epochs on dev only. |
| `experiments/bcss_wcsp/multiscale/frozen_runtime.py` | Rebuild exact November 22 sources into `data/runtime/bcss_20261122/` and verify their hashes. |
| `experiments/pannuke_wcsp/organ_wcsp/run_all.py` | PanNuke organ driver: `--organ`, `--folds`, stage `prepare/infer/dev/test`. |
| `Project_Docs_D7/PanNuke/smoke_check.py` | NumPy-only recount of saved PanNuke Breast results. |
| `Project_Docs_D7/QA_Handoff/verify_bcss_saved.py --repo .` | NumPy-only recount of saved BCSS November 29 results. |

### Configuration and environment variables

| Variable | Used by | Default | Meaning |
| --- | --- | --- | --- |
| `WCSP_DATA` | BCSS configs (`dataset.root: $WCSP_DATA/bcss`) | `/scratch1/$USER/data` in SLURM scripts; set it yourself locally | Parent folder of datasets |
| `WCSP_OUT` | `paths.cache`, `paths.runs` in configs | `/scratch1/$USER/wcsp` in SLURM scripts | Root for probability caches and run outputs |
| `BCSS_ROOT` | `benchmarks.bcss.loader`, benchmark scripts | `data/bcss` | BCSS dataset folder |
| `PANNUKE_ROOT` | `wcsp/data/pannuke.py` (unused by results) | `data/pannuke` | PanNuke folder for the early adapter |
| `TIATOOLBOX_HOME` | `wcsp/classifiers/tia_model.py` | Repository-root `data/tiatoolbox` (wrapper default) | Where pretrained weights are cached |
| `WCSP_ENV` | SLURM scripts | `/scratch1/$USER/envs/wcsp` | Virtual environment to activate |
| `HF_HOME` | foundation-model scripts | Hugging Face default | Model download cache |
| `SLURM_ARRAY_TASK_ID` | `cli.py` | unset | Picks the shard when `--shard` is not given |

No API keys, tokens or `.env` files are needed. Kaggle, HistomicsTK, Warwick and Hugging Face downloads used here are public.

## 7. Data and artifact map

![Storage tiers and how each comes back](assets/storage_tiers.svg)

| Artifact | Location | Size | Source of truth / how to get it | Checksum |
| --- | --- | --- | --- | --- |
| BCSS Kaggle release (224 and 512 variants) | `data/bcss/` or `$BCSS_ROOT` | ~8.3 GB zip | `python3 scripts/download_bcss.py` (CC0, no login) | Not published by upstream |
| BCSS preparation v2 (0.25 MPP ROIs, 512 tiles) | `data/bcss/` + `manifest.json` | large (raw ROIs + tiles) | `scripts/prepare_bcss_upstream.py` / `prepare_bcss_v2.sbatch` | Per-ROI records in `manifest.json` |
| PanNuke fold archives | `benchmarks/pannuke/data/fold_*.zip` | ~659 MB (fold 2) | Warwick TIA download (see PanNuke guide) | Not published by upstream |
| PanNuke sample | `benchmarks/pannuke/data/sample_fold2/` | small | Git | — |
| HoVer-Net checkpoint | `benchmarks/pannuke/data/cache/models/hovernet_fast-pannuke.pth` | ~151 MB | Hugging Face `TIACentre/TIAToolbox_pretrained_weights` | SHA256 `789b2be8...e57e8` (PanNuke guide) |
| TIAToolbox BCSS U-Net weights (`fcn_resnet50_unet-bcss.pth`) | `$TIATOOLBOX_HOME` | not recorded | Downloaded automatically by TIAToolbox on first use | — |
| BCSS full-resolution U-Net | `models/bcss_fullres_unet/best.pt` | 147,627,952 B | Git LFS | `SHA256SUMS` (`9cceca98...8e17`) |
| Frozen BCSS dev inputs (185 tiles) | `data/fullres_multiscale_20261115/inputs/*.npz` | ~510 MB | Git LFS | `SHA256SUMS` + `protocol.json` |
| BCSS probability caches (dev/val) | `$WCSP_OUT/cache/`, `data/tonight/cache/` | GBs | Regenerate with `predict` (or the full-res predict job) | Validation caches identified by hashes in `validation_protocol.json` |
| BCSS run outputs | `$WCSP_OUT/runs/`, `data/outputs/` | varies | Regenerate with `solve` | — |
| BCSS archived results | `experiments/bcss_wcsp/results/full512_*/` | small | Git | Protocol/runtime JSON with source hashes |
| PanNuke HoVer-Net caches | `experiments/pannuke_wcsp/*/cache/` | ~342 MB (organ) | Regenerate with the `infer` stage | Inference receipts in each study folder |
| PanNuke archived results | `experiments/pannuke_wcsp/<study>/` (`frozen.json`, `evaluation.json`, `per_patch.csv`, `*.npz`) | small | Git | `source_manifest.json`, `test_receipt.json` |
| Colon organ archive | branch `organ-wcsp-colon` at `1ac322c` ([draft PR #3](https://github.com/urvib3/csci-401-capstone-histopathology/pull/3)) | small | Git (not yet on `main`) | Hash chain checked by QA |
| SLURM logs | `/scratch1/$USER/wcsp_logs/` or `data/logs/` | small | Local only | — |
| Deliverable figures | `deliverables/figures_20261123/`, `experiments/*/figures/` | small | Git; scripts beside them regenerate | — |
| Website | `docs/` | small | Git; GitHub Pages | — |

**Rule of thumb:** if it is in Git or Git LFS, `git clone` + `git lfs pull` restores it. If it comes from a public upstream, the download scripts restore it. Everything else is a regenerable cache with no backup. Runbook section 6 covers what that means in practice.

## 8. Testing

```sh
python -m pytest tests -q            # 121 tests, no datasets needed
python -m pytest tests/wcsp -q       # solver/model/pipeline only
```

The suite imports `pandas` and `pyyaml` (via `wcsp.config` and `wcsp.pipeline`) besides `requirements.txt`, so a plain `pip install -r requirements.txt` is not enough (QA-03). The pinned BCSS environment (`experiments/bcss_wcsp/requirements-training.txt`) has them all. After Ryan's fix `1114f22`, independent QA on `3c8f7af` recorded **121 passed, zero failures or skips** on 6 December 2026. See the [QA follow-up](../QA_Handoff/QA_FOLLOWUP_2026-12-06.md). The earlier 117/4 result remains historical evidence in the original handoff notes. PanNuke study folders carry their own `unittest` tests (`python -m unittest discover -s experiments/pannuke_wcsp/<study>`). Some need local caches.

## 9. Extending the system

- **New solver:** implement `solve(problem, init) -> SolveResult` (see `wcsp/solve/base.py`). Keep it monotone where possible: start from `init` and never return a higher energy. Register a `name` in `wcsp/solve/factory.py`, add a toy-problem test under `tests/wcsp/`, then use it from a config's `solver:` block.
- **New classifier:** implement the `PixelClassifier` protocol in `wcsp/classifiers/base.py` (`predict(samples) -> list[Prediction]`, probabilities `(K, h, w)` in WCSP label order over the sample's grid window). Add it to `classifier_for` in `pipeline.py` under a **new name** so its cache is separate.
- **New dataset:** add an adapter in `wcsp/data/` returning `Sample`s with `grid_image`/`grid_target` in WCSP label order, and add a branch for it in `load_dataset` in `wcsp/data/__init__.py`.
- **New cost table:** put a 5 × 5 symmetric CSV in `experiments/bcss_wcsp/configs/tables/` and set `problem.table` to its path, or generate one with `python -m wcsp elicit --split fit`.
- **New PanNuke study:** copy the pattern of `organ_wcsp/`: a new dated folder with its own `split.json`, fit/dev/test stages, a frozen settings file before test, and a README. Don't edit archived folders.
- **New experiment config:** copy `experiments/bcss_wcsp/configs/bcss_unet.yaml`, change `name` (it names the run directory), tune on `dev` with a sweep file, and run `val` once.
