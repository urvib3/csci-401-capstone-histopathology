"""Draw the architecture and runbook diagrams as SVG (website) and PNG (PDF export).

Documentation-only dependency: matplotlib. Run from any directory:

    python Project_Docs_D7/Architecture/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False   # keep "$WCSP_OUT" literal
matplotlib.rcParams["svg.fonttype"] = "none"      # real text in the SVG
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

# One colour per kind of component, used the same way in every diagram.
COLOURS = {
    "data": "#e3eef6",       # external or raw data
    "model": "#fbeedd",      # neural networks / pretrained weights
    "code": "#e6f2e6",       # repository code that transforms things
    "artifact": "#f1e8f6",   # files written by the code
    "publish": "#f4f4f4",    # documents and website
}
EDGE = "#3d4b55"
TEXT = "#1f2b33"


def new_figure(width, height):
    figure, axes = plt.subplots(figsize=(width, height))
    axes.set_xlim(0, width)
    axes.set_ylim(0, height)
    axes.axis("off")
    return figure, axes


def draw_box(axes, x, y, width, height, title, detail, kind):
    """Draw a rounded box whose lower-left corner is (x, y)."""
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=COLOURS[kind], edgecolor=EDGE, linewidth=1.1,
    )
    axes.add_patch(box)
    axes.text(x + width / 2, y + height - 0.22, title, ha="center", va="top",
              fontsize=10.5, fontweight="bold", color=TEXT)
    if detail:
        axes.text(x + width / 2, y + height - 0.52, detail, ha="center", va="top",
                  fontsize=8.6, color=TEXT, linespacing=1.35)
    return {"left": (x, y + height / 2), "right": (x + width, y + height / 2),
            "top": (x + width / 2, y + height), "bottom": (x + width / 2, y)}


def draw_arrow(axes, start, end, label=None, label_offset=(0, 0.12)):
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                            color=EDGE, linewidth=1.2, shrinkA=2, shrinkB=2)
    axes.add_patch(arrow)
    if label:
        middle_x = (start[0] + end[0]) / 2
        middle_y = (start[1] + end[1]) / 2
        axes.text(middle_x + label_offset[0], middle_y + label_offset[1], label, ha="center", va="bottom",
                  fontsize=8, color="#4c5b66", style="italic")


def draw_legend(axes, x, y):
    names = [("data", "Data"), ("model", "Model weights"), ("code", "Repository code"),
             ("artifact", "Written artifacts"), ("publish", "Documents / site")]
    for name, label in names:
        swatch = FancyBboxPatch((x, y), 0.25, 0.18, boxstyle="round,pad=0.01",
                                facecolor=COLOURS[name], edgecolor=EDGE, linewidth=0.8)
        axes.add_patch(swatch)
        axes.text(x + 0.35, y + 0.09, label, va="center", fontsize=8.4, color=TEXT)
        x += 1.55 + 0.05 * len(label)


def save(figure, name):
    ASSETS.mkdir(exist_ok=True)
    svg_path = ASSETS / f"{name}.svg"
    figure.savefig(svg_path, bbox_inches="tight")
    # Keep generated path data free of trailing whitespace in Git diffs.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    figure.savefig(ASSETS / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("wrote", ASSETS / f"{name}.svg")


def system_overview():
    figure, axes = new_figure(13, 7.4)

    bcss_data = draw_box(axes, 0.2, 5.3, 2.7, 1.5, "BCSS images + masks",
                         "Kaggle 512 tiles or\nHistomicsTK ROIs (0.25 MPP)\n$BCSS_ROOT, $WCSP_DATA", "data")
    pannuke_data = draw_box(axes, 0.2, 2.6, 2.7, 1.5, "PanNuke folds",
                            "Warwick fold_*.zip\nimages / masks / types\nbenchmarks/pannuke/data", "data")

    unet = draw_box(axes, 3.4, 5.3, 2.7, 1.5, "U-Net (BCSS)",
                    "TIAToolbox pretrained or\nfull-res checkpoint (Git LFS)\nwcsp/classifiers", "model")
    hovernet = draw_box(axes, 3.4, 2.6, 2.7, 1.5, "HoVer-Net (PanNuke)",
                        "frozen hovernet_fast-pannuke\nnucleus masks + 6 TP probs\nexperiments/pannuke_wcsp", "model")

    cache = draw_box(axes, 6.6, 3.95, 2.6, 1.5, "Probability caches",
                     "float16 .npz shards\n$WCSP_OUT/cache, organ cache/\nregenerable, not in Git", "artifact")

    solver = draw_box(axes, 9.7, 3.95, 3.0, 1.5, "WCSP build + solve",
                      "unary -log p + pairwise rules\nblocks / ICM / toulbar2 /\npresence / hierarchy / regions", "code")

    results = draw_box(axes, 9.7, 1.3, 3.0, 1.6, "Scored results",
                       "confusions, per-sample CSV,\nsummary / bootstrap JSON\nexperiments/*/results", "artifact")

    documents = draw_box(axes, 5.0, 0.6, 3.6, 1.3, "Deliverables + website",
                         "deliverables/*.md, figures,\nProject_Docs_D7 guides,\ndocs/ on GitHub Pages", "publish")

    draw_arrow(axes, bcss_data["right"], unet["left"], "tiles")
    draw_arrow(axes, pannuke_data["right"], hovernet["left"], "patches")
    draw_arrow(axes, unet["right"], (cache["left"][0], cache["left"][1] + 0.35), None)
    draw_arrow(axes, hovernet["right"], (cache["left"][0], cache["left"][1] - 0.35), None)
    draw_arrow(axes, cache["right"], solver["left"], "load")
    draw_arrow(axes, solver["bottom"], results["top"], "score vs ground truth", (-1.05, -0.05))
    draw_arrow(axes, results["left"], documents["right"], "figures / tables", (-0.35, 0.3))
    axes.text(0.2, 1.9, "Both datasets also supply the ground-truth\nmasks used for scoring; no data leaves\nthe machine that runs the code.",
              fontsize=8.4, color="#4c5b66", style="italic", va="top")

    draw_legend(axes, 0.2, 7.05)
    save(figure, "system_overview")


def bcss_flow():
    figure, axes = new_figure(13, 5.6)

    config = draw_box(axes, 0.2, 3.6, 2.8, 1.6, "Experiment YAML",
                      "experiments/bcss_wcsp/configs\ndataset, classifier, problem,\nsolver, paths (+ --set)", "code")
    data = draw_box(axes, 0.2, 0.6, 2.8, 1.6, "BCSS adapter",
                    "wcsp/data/bcss.py\nsplits fit / dev / val\nlabels remapped to WCSP order", "data")
    predict = draw_box(axes, 3.6, 2.1, 2.8, 1.6, "predict",
                       "classifier_for(cfg)\nProbStore.write\nshard_i_of_n.npz", "code")
    problem = draw_box(axes, 7.0, 3.6, 2.8, 1.6, "build_problem",
                       "wcsp/model\nunary, offsets, weights,\nb table, optional f terms", "code")
    solve = draw_box(axes, 7.0, 0.6, 2.8, 1.6, "get_solver(spec).solve",
                     "wcsp/solve/factory.py\nstarts from argmax labels\nreturns SolveResult", "code")
    run = draw_box(axes, 10.3, 2.1, 2.6, 1.6, "Run directory",
                   "$WCSP_OUT/runs/<run>/<split>\nconfig.json, shard npz/csv,\nsummary.csv, bootstrap.json", "artifact")

    draw_arrow(axes, config["right"], (predict["left"][0], predict["left"][1] + 0.4))
    draw_arrow(axes, data["right"], (predict["left"][0], predict["left"][1] - 0.4))
    draw_arrow(axes, predict["right"], problem["left"], None)
    draw_arrow(axes, problem["bottom"], solve["top"], "GridProblem", (0.55, -0.1))
    draw_arrow(axes, solve["right"], run["left"], None)
    axes.text(10.3, 1.9, "run dir holds labels + scores;\nsummarize / compare / show\nread only this directory", fontsize=8.4, va="top",
              color="#4c5b66", style="italic")

    draw_legend(axes, 0.2, 5.3)
    save(figure, "bcss_dataflow")


def pannuke_flow():
    figure, axes = new_figure(13, 3.7)

    fold = draw_box(axes, 0.2, 1.2, 2.3, 1.7, "Fold archive",
                    "fold_2.zip (Breast, Colon)\nfolds 1-3 (Adrenal)", "data")
    split = draw_box(axes, 2.9, 1.2, 2.3, 1.7, "Frozen split",
                     "split.json\nfit / dev / test\nexcludes used IDs", "artifact")
    hover = draw_box(axes, 5.6, 1.2, 2.3, 1.7, "HoVer-Net inference",
                     "4 overlapping tiles\nwatershed masks\ncache/pred_*.npz", "model")
    wcsp_box = draw_box(axes, 8.3, 1.2, 2.3, 1.7, "Nucleus WCSP",
                        "fit priors on fit only\ntune on dev\nfreeze -> frozen.json", "code")
    score = draw_box(axes, 11.0, 1.2, 1.8, 1.7, "Test once",
                     "evaluation.json\nper_patch.csv\nconfusions.npz", "artifact")

    draw_arrow(axes, fold["right"], split["left"])
    draw_arrow(axes, split["right"], hover["left"])
    draw_arrow(axes, hover["right"], wcsp_box["left"])
    draw_arrow(axes, wcsp_box["right"], score["left"])
    axes.text(0.2, 0.55, "Driver: experiments/pannuke_wcsp/organ_wcsp/<organ>/run_all.py "
              "(stages run in order; each stage refuses to overwrite a frozen or tested result).",
              fontsize=8.6, color="#4c5b66", style="italic")

    draw_legend(axes, 0.2, 3.25)
    save(figure, "pannuke_dataflow")


def storage_tiers():
    figure, axes = new_figure(13, 4.6)

    git = draw_box(axes, 0.2, 1.0, 3.0, 2.3, "Git (GitHub)",
                   "code, configs, SLURM scripts\nsaved results JSON/CSV/NPZ\nfigures, deliverables, docs/\n\nrestore: git clone", "code")
    lfs = draw_box(axes, 3.4, 1.0, 3.0, 2.3, "Git LFS (GitHub)",
                   "BCSS checkpoint best.pt\n185 dev input .npz\nSHA256SUMS beside each\n\nrestore: git lfs pull\n+ sha256sum -c", "model")
    public = draw_box(axes, 6.6, 1.0, 3.0, 2.3, "Public upstream",
                      "BCSS (Kaggle / HistomicsTK)\nPanNuke folds (Warwick)\nTIAToolbox / HF weights\n\nrestore: download scripts\n+ checksums", "data")
    local = draw_box(axes, 9.8, 1.0, 3.0, 2.3, "Local / cluster only",
                     "probability caches, run dirs\n$WCSP_OUT, data/outputs,\nscratch1 logs, organ cache/\n\nrestore: regenerate\n(no backup exists)", "artifact")

    axes.text(6.5, 3.75, "Where each kind of artifact lives, and how it comes back", ha="center",
              fontsize=11, fontweight="bold", color=TEXT)
    axes.text(6.5, 0.45, "Left to right: decreasing durability. Anything only in the right-hand tier "
              "is lost with its machine or scratch purge.", ha="center", fontsize=8.6,
              color="#4c5b66", style="italic")
    save(figure, "storage_tiers")


if __name__ == "__main__":
    system_overview()
    bcss_flow()
    pannuke_flow()
    storage_tiers()
