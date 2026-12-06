"""Independently recount the published BCSS follow-up without inference or tuning.

Requires NumPy only. All experiment inputs are opened read-only. The original
solver and metric functions are deliberately not imported.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np


LABELS = ["neoplastic", "inflammatory", "connective", "dead", "healthy"]


def read_json(path):
    return json.loads(path.read_text())


def metrics(matrix):
    matrix = np.asarray(matrix, dtype=float)
    correct = np.diag(matrix)
    truth = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = correct / (truth + predicted - correct)
        dice = 2 * correct / (truth + predicted)
        precision = correct / predicted
        recall = correct / truth
    values = {"pixel_acc": float(correct.sum() / matrix.sum()),
              "mIoU": float(np.nanmean(iou)), "mDice": float(np.nanmean(dice))}
    for index, label in enumerate(LABELS):
        for key, vector in [("IoU", iou), ("Dice", dice), ("Prec", precision), ("Rec", recall)]:
            values[key + "_" + label] = float(vector[index])
    return values


def bootstrap_scores(matrices, groups):
    names, membership = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(0).integers(len(names), size=(2000, len(names)))
    result = {}
    for method, matrix in matrices.items():
        grouped = np.zeros((len(names), 5, 5), dtype=np.int64)
        np.add.at(grouped, membership, matrix)
        pooled = grouped[draws].sum(axis=1)
        correct = np.diagonal(pooled, axis1=1, axis2=2)
        union = pooled.sum(axis=1) + pooled.sum(axis=2) - correct
        with np.errstate(invalid="ignore", divide="ignore"):
            result[method] = np.nanmean(correct / union, axis=1)
    return result


def verify(repo):
    folder = repo / "experiments/bcss_wcsp/results/full512_20261129"
    summary = read_json(folder / "validation.json")
    protocol_path = folder / "validation_protocol.json"
    protocol = read_json(protocol_path)
    digest = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert digest == summary["protocol_sha256"], "Validation protocol hash mismatch"
    records = protocol["samples"]
    ids = [row["id"] for row in records]
    groups = [row["roi"] for row in records]
    assert len(ids) == len(set(ids)) == summary["scored"] == 3229
    assert len(set(groups)) == 45
    assert len(protocol["ignored_tiles"]) == summary["ignored"] == 799
    assert summary["validation_tiles"] == len(ids) + summary["ignored"] == 4028
    ignored_ids = set(protocol["ignored_tiles"])
    assert not set(ids) & ignored_ids, "Ignored and scored tile IDs overlap"
    baseline = np.asarray([row["argmax_confusion"] for row in records], dtype=np.int64)
    matrices = {"unet": baseline}
    with np.load(folder / "validation_confusions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], ids)
        np.testing.assert_array_equal(archive["rois"], groups)
        for name in archive.files:
            if name not in ("ids", "rois"):
                matrices[name] = archive[name]
    for name, matrix in matrices.items():
        assert matrix.shape == (3229, 5, 5), name
        assert np.issubdtype(matrix.dtype, np.integer) and (matrix >= 0).all(), name
        np.testing.assert_array_equal(matrix.sum(axis=2), baseline.sum(axis=2))
        np.testing.assert_array_equal(matrix.sum(axis=(1, 2)),
                                      [row["labeled_pixels"] for row in records])
    calculated = {name: metrics(matrix.sum(axis=0)) for name, matrix in matrices.items()}
    for key, value in summary["baseline"].items():
        np.testing.assert_allclose(calculated["unet"][key], value, rtol=0, atol=1e-12)
    dev_protocol = read_json(folder / "corrections_dev_protocol.json")
    dev_treatments = {row["name"]: row for row in dev_protocol["treatments"]}
    for treatment in protocol["treatments"]:
        expected = copy.deepcopy(dev_treatments[treatment["name"]])
        expected["config"]["dataset"]["split"] = "val"
        assert treatment == expected, "Validation settings differ from dev selection"
    dev_summary = read_json(folder / "corrections_dev.json")
    assert len(dev_summary["results"]) == 40
    assert all(row["status"] == "Complete" for row in dev_summary["results"])
    bootstrap = bootstrap_scores(matrices, groups)
    comparisons = []
    assert len(summary["results"]) == 4
    assert {row["name"] for row in summary["results"]} == set(matrices) - {"unet"}
    for row in summary["results"]:
        name = row["name"]
        assert row["status"] == "Complete" and row["samples"] == row["expected"] == 3229
        for key, value in row["metrics"].items():
            np.testing.assert_allclose(calculated[name][key], value, rtol=0, atol=1e-12)
        for key, control in [("vs_unet", "unet"), ("vs_control", row["control"])]:
            reported = row[key]
            delta = calculated[name]["mIoU"] - calculated[control]["mIoU"]
            draws = bootstrap[name] - bootstrap[control]
            low, high = np.quantile(draws, [0.025, 0.975])
            np.testing.assert_allclose([delta, low, high, float((draws <= 0).mean())],
                [reported["delta_mIoU"], reported["ci_low"], reported["ci_high"],
                 reported["p_not_better"]], rtol=0, atol=1e-12)
            assert reported["groups"] == 45
            comparisons.append({"method": name, "control": control, "delta": delta,
                                "ci95": [float(low), float(high)]})
    return {"passed": True, "scope": "Saved confusion matrices and protocol only",
            "scored_tiles": 3229, "ignored_tiles": 799, "roi_groups": 45,
            "methods_checked_including_baseline": len(matrices),
            "bootstrap_replicates": 2000, "bootstrap_seed": 0,
            "validation_protocol_sha256": digest,
            "development_settings_preserved": True,
            "miou": {name: row["mIoU"] for name, row in calculated.items()},
            "comparisons": comparisons,
            "not_verified": ["Raw images or inference", "Per-pixel edit locations",
                             "Solver trajectories, convergence or timings",
                             "Development scores from per-tile matrices",
                             "Patient independence or a new unseen test cohort"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    print(json.dumps(verify(args.repo.resolve()), indent=2))


if __name__ == "__main__":
    main()
